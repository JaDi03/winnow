"""Set up a Winnow subnet as its owner, register its miners, or start one on a local chain.

    python -m winnow.subnet.owner configure --network test --netuid N --wallet OWNER
    python -m winnow.subnet.owner register --network test --netuid N --wallet MINERS \
        --max-burn-tao 0.1
    python -m winnow.subnet.owner localnet

`configure` and `register` read the chain first and write only what differs from Winnow's
settings, so running them again finishes what a refused write left. The coldkey signs on this
machine and the SDK asks for its password. They exit with 0 when the subnet matches, 1 when the
chain refused a write, and 2 when they stopped: a check failed before signing, or the chain
could not be read.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, cast

from winnow.subnet.onchain import STALL_SECONDS
from winnow.subnet.settings import PROFILES, SPEC_VERSION

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from bittensor import Intent, Wallet
    from bittensor.client import Client
    from bittensor.keyfiles import Keypair

DONE, REFUSED, STOPPED = 0, 1, 2
LOCAL = "local"
MECHANISMS = 2
# under Yuma, max_allowed_uids times the mechanism count is at most 256
MAX_UIDS = 256 // MECHANISMS
# a write that waits for the chain's change before it: the count needs the UID cap, the split
# needs the count
NEEDS = {"mechanisms": "uids", "split": "mechanisms"}
FREEZE_ERROR = "AdminActionProhibitedDuringWeightsWindow"
# the pool dropped these before they ran, and the SDK says to sign them again
RESUBMIT = frozenset({"Invalid", "Dropped", "Usurped"})
# 75/25 between curators (mechid 0) and poisoners (mechid 1), in parts of 65,535;
# mechanism 0 keeps the rounding, as the chain does with an even split
MECHANISM_SPLIT = (49_151, 16_384)
U64_MAX = 2**64 - 1
_OWNER, _VALIDATORS = U64_MAX // 10, U64_MAX * 2 // 5
# burn, recycle, owner 0.10, validators 0.40 and miners the rest (0.50), in parts of u64::MAX
EMISSION = (0, 0, _OWNER, _VALIDATORS, U64_MAX - _OWNER - _VALIDATORS)
VALIDATOR_SLOT = 3
# the raw value on chain of each hyperparameter Winnow sets
HYPERPARAMETERS: dict[str, int] = {
    "commit_reveal_weights_enabled": 1,
    "liquid_alpha_enabled": 1,
    "collateral_lock_share": 32_768,  # 0.5 of 65,535
    "collateral_drain_ratio": 2**64,  # 1.0 as a U64F64 fixed point
    "weights_version": SPEC_VERSION,
}
# liquid alpha needs Yuma 3, which the chain reports as yuma_version and sets as yuma3_enabled
YUMA_VERSION = 3
IDENTITY = {
    "subnet_name": "Winnow",
    "github_repo": "https://github.com/JaDi03/winnow",
    "description": "Miners pick the rows of a text batch that teach a model the most.",
}
IDENTITY_FIELDS = (
    "subnet_name",
    "github_repo",
    "subnet_contact",
    "subnet_url",
    "discord",
    "description",
    "logo_url",
    "additional",
)
# a local chain's throwaway wallets: the coordinator, an independent validator and the miners
LOCAL_OWNER, LOCAL_INDEPENDENT, LOCAL_MINERS, LOCAL_VALIDATOR_HOTKEY = (
    "owner",
    "independent",
    "miners",
    "validator",
)
LOCAL_FUNDS = {LOCAL_OWNER: 2000.0, LOCAL_INDEPENDENT: 300.0, LOCAL_MINERS: 200.0}
LOCAL_STAKE_TAO = 100.0
LOCAL_MAX_BURN_TAO = 10.0
# a new local subnet runs 10-block epochs, and the chain's 10-block freeze window would leave one
# block in 11 for owner changes
LOCAL_FREEZE_WINDOW = 2


class OwnerError(RuntimeError):
    """A subnet this script cannot set up, or a chain it cannot read."""


@dataclass(frozen=True, slots=True)
class SubnetState:
    """What the chain says about a subnet, as `configure` compares it."""

    owner: str
    max_uids: int
    mechanisms: int
    split: tuple[int, ...]
    emission: tuple[int, ...]
    gamma: int
    min_validator: int
    hyperparameters: Mapping[str, int]
    identity: Mapping[str, str]


@dataclass(frozen=True, slots=True)
class Change:
    """One write `configure` would make: which setting, its value now and Winnow's."""

    kind: str
    name: str
    current: object
    wanted: object

    def line(self) -> str:
        """Return the change as one line of the plan."""
        return f"{self.name}: {self.current} -> {self.wanted}"


def refusals(state: SubnetState, signer: str) -> list[str]:
    """Return why `configure` must not sign anything for this subnet, if it must not."""
    out = []
    if state.owner != signer:
        out.append(f"the coldkey {signer} does not own this subnet; {state.owner} does")
    if state.gamma:
        out.append("the subnet has gamma shares, and Winnow sets the split only without them")
    if EMISSION[VALIDATOR_SLOT] < state.min_validator:
        floor = (state.min_validator - 1) / U64_MAX
        out.append(f"the chain needs a validator share above {floor:.4f}, over Winnow's 0.40")
    missing = sorted(set(HYPERPARAMETERS) - set(state.hyperparameters))
    if missing:
        out.append(f"this chain has no hyperparameter {', '.join(missing)}")
    return out


def changes(state: SubnetState) -> list[Change]:
    """Return every write that brings the subnet to Winnow's settings, in the order they go."""
    out = []
    if state.max_uids > MAX_UIDS:
        out.append(Change("uids", "max_allowed_uids", state.max_uids, MAX_UIDS))
    if state.mechanisms != MECHANISMS:
        out.append(Change("mechanisms", "mechanism_count", state.mechanisms, MECHANISMS))
    # a new mechanism count resets the split, so the split is set after it
    if state.mechanisms != MECHANISMS or state.split != MECHANISM_SPLIT:
        split = list(state.split)
        out.append(Change("split", "mechanism_emission_split", split, list(MECHANISM_SPLIT)))
    if state.emission != EMISSION:
        out.append(Change("emission", "emission_weights", list(state.emission), list(EMISSION)))
    yuma = state.hyperparameters.get("yuma_version")
    if yuma != YUMA_VERSION:
        out.append(Change("hyperparameter", "yuma3_enabled", f"yuma_version {yuma}", 1))
    for name, wanted in HYPERPARAMETERS.items():
        current = state.hyperparameters.get(name)
        if current != wanted:
            out.append(Change("hyperparameter", name, current, wanted))
    identity = dict(state.identity)
    if any(identity.get(key) != value for key, value in IDENTITY.items()):
        shown = {key: identity.get(key) for key in IDENTITY}
        # the chain replaces the whole identity, so the fields Winnow does not set are kept
        out.append(Change("identity", "identity", shown, {**identity, **IDENTITY}))
    return out


class OwnerChain(Protocol):
    """The chain as the subnet owner reads and writes it."""

    async def state(self, netuid: int) -> SubnetState:
        """Return the subnet's settings."""
        ...

    async def frozen(self, netuid: int) -> bool:
        """Return whether the chain takes no owner changes now, just before an epoch."""
        ...

    async def next_epoch(self, netuid: int) -> None:
        """Wait until the subnet's next epoch has run."""
        ...

    async def write(self, netuid: int, change: Change) -> str | None:
        """Make one change; return None when the chain accepts it, or why it did not."""
        ...


async def configure(
    chain: OwnerChain, netuid: int, signer: str, *, dry_run: bool, say: Callable[[str], None]
) -> int:
    """Bring a subnet to Winnow's settings, writing only what differs."""
    state = await chain.state(netuid)
    stops = refusals(state, signer)
    for reason in stops:
        say(f"stopped before signing: {reason}")
    if stops:
        return STOPPED
    todo = changes(state)
    if not todo:
        say(f"netuid {netuid} already has Winnow's settings")
        return DONE
    for change in todo:
        say(f"to set {change.line()}")
    if dry_run:
        return DONE
    failed: set[str] = set()
    for change in todo:
        needed = NEEDS.get(change.kind)
        if needed in failed:
            say(f"not tried {change.name}: the change it needs first did not go through")
            failed.add(change.kind)
            continue
        if await chain.frozen(netuid):
            say("waiting for the next epoch: the chain takes no owner changes just before one")
            await chain.next_epoch(netuid)
        why = await chain.write(netuid, change)
        if why is None:
            say(f"set {change.name}")
            continue
        say(f"refused {change.name}: {why}")
        failed.add(change.kind)
    return REFUSED if failed else DONE


class RegisterChain(Protocol):
    """The chain as a miner's coldkey reads it and registers hotkeys."""

    async def owner(self, netuid: int) -> str:
        """Return the coldkey that owns the subnet."""
        ...

    async def uid(self, netuid: int, hotkey: str) -> int | None:
        """Return the hotkey's UID on the subnet, or None if it is not registered."""
        ...

    async def burn(self, netuid: int) -> float:
        """Return what a registration costs now, in TAO."""
        ...

    async def register(self, netuid: int, hotkey: str, max_burn: float) -> str | None:
        """Register the hotkey; return None when the chain accepts it, or why it did not."""
        ...


async def register(  # noqa: PLR0913 - each argument is one input the operator gives
    chain: RegisterChain,
    netuid: int,
    coldkey: str,
    hotkeys: Mapping[str, str],
    *,
    max_burn: float,
    say: Callable[[str], None],
) -> int:
    """Register each hotkey that is not on the subnet yet, never above `max_burn` TAO."""
    if coldkey == await chain.owner(netuid):
        say(
            f"stopped before signing: {coldkey} owns the subnet, and a miner under the "
            "owner's coldkey earns nothing (its emission is burned)"
        )
        return STOPPED
    refused = False
    for name, hotkey in hotkeys.items():
        uid = await chain.uid(netuid, hotkey)
        if uid is not None:
            say(f"{name} is already registered as UID {uid}")
            continue
        price = await chain.burn(netuid)
        if price > max_burn:
            say(f"not sent {name}: a registration costs {price} TAO, over --max-burn-tao")
            refused = True
            continue
        why = await chain.register(netuid, hotkey, max_burn)
        if why is None:
            say(f"registered {name} for at most {max_burn} TAO")
        else:
            say(f"refused {name}: {why}")
            refused = True
    return REFUSED if refused else DONE


def _why(result: object) -> str | None:
    if getattr(result, "success", False):
        return None
    return str(getattr(result, "message", "")) or "the chain refused it"


def _dropped(result: object) -> bool:
    """Return whether the pool dropped the transaction before it ran."""
    name = getattr(getattr(result, "error", None), "name", None)
    return _why(result) is not None and name in RESUBMIT


class SdkOwner:
    """The Bittensor SDK behind `OwnerChain`, signing with the owner's coldkey."""

    def __init__(self, client: Client, wallet: Wallet) -> None:
        """Read with `client`, an open `bittensor.Subtensor`; sign with `wallet`."""
        self.client, self.wallet = client, wallet

    async def state(self, netuid: int) -> SubnetState:
        """Read the subnet's settings."""
        client = self.client
        params = await client.read("subnet_hyperparameters", netuid=netuid)
        weights = await client.read("subnet_emission_weights", netuid=netuid)
        if params is None or weights is None:
            msg = f"netuid {netuid} does not exist on this network"
            raise OwnerError(msg)
        owner = await client.query(("SubtensorModule", "SubnetOwner"), [netuid])
        max_uids = await client.query(("SubtensorModule", "MaxAllowedUids"), [netuid])
        identity = await client.read("subnet_identity", netuid=netuid) or {}
        return SubnetState(
            owner=str(owner),
            max_uids=int(max_uids),
            mechanisms=int(await client.read("mechanism_count", netuid=netuid)),
            split=tuple(await client.read("mechanism_emission_split", netuid=netuid)),
            emission=tuple(int(w) for w in weights.weights),
            gamma=int(weights.gamma_share),
            min_validator=int(weights.min_validator),
            hyperparameters={
                name: int(value) for name, value in params.items() if isinstance(value, (bool, int))
            },
            identity={key: str(value) for key, value in identity.items()},
        )

    async def frozen(self, netuid: int) -> bool:
        """Return whether the subnet is inside the admin freeze window before its epoch."""
        left = await self.client.read("blocks_until_next_epoch", netuid=netuid)
        window = await self.client.query(("SubtensorModule", "AdminFreezeWindow"))
        return left is not None and int(left) <= int(window or 0)

    async def next_epoch(self, netuid: int) -> None:
        """Wait for the next epoch, giving up if the chain stalls."""
        left = await self.client.read("blocks_until_next_epoch", netuid=netuid)
        timeout = (int(left or 0) + 1) * await self.client.block_time() + STALL_SECONDS
        await self.client.wait_for_epoch(netuid, timeout=timeout)

    async def write(self, netuid: int, change: Change) -> str | None:
        """Sign one change with the owner's coldkey, once more after an epoch if it froze."""
        try:
            result = await self._send(netuid, change)
            error = getattr(result, "error", None)
            if _why(result) is not None and getattr(error, "name", None) == FREEZE_ERROR:
                await self.next_epoch(netuid)
                result = await self._send(netuid, change)
            return _why(result)
        except Exception as exc:  # noqa: BLE001 - one refused write is reported and the others go on
            return f"{type(exc).__name__}: {exc}"

    async def _send(self, netuid: int, change: Change) -> object:
        import bittensor as bt  # noqa: PLC0415

        wanted = change.wanted
        if change.kind == "split" and isinstance(wanted, list):
            # the SDK has no intent for the split between mechanisms; its guide uses this call
            call = bt.calls.AdminUtils.sudo_set_mechanism_emission_split(
                netuid=netuid, maybe_split=wanted
            )
            return await self.client.submit_call(call, self.wallet)
        intent: Intent
        if change.kind == "mechanisms" and isinstance(wanted, int):
            intent = bt.SetMechanismCount(netuid=netuid, mechanism_count=wanted)
        elif change.kind == "emission" and isinstance(wanted, list):
            slots: list[int | str] = list(range(len(wanted)))
            intent = bt.SetSubnetEmissionWeights(netuid=netuid, slots=slots, values=wanted)
        elif change.kind in {"uids", "hyperparameter"} and isinstance(wanted, int):
            intent = bt.SetHyperparameter(netuid=netuid, name=change.name, value=wanted)
        elif change.kind == "identity" and isinstance(wanted, dict):
            fields = {key: str(wanted.get(key) or "") for key in IDENTITY_FIELDS}
            intent = bt.SetSubnetIdentity(netuid=netuid, **fields)
        else:
            msg = f"no write for {change.kind} {wanted!r}"
            raise OwnerError(msg)
        return await self.client.execute(intent, self.wallet)


class SdkRegistrar:
    """The Bittensor SDK behind `RegisterChain`, paying with the miners' coldkey."""

    def __init__(self, client: Client, wallet: Wallet) -> None:
        """Read with `client`; pay and sign with `wallet`'s coldkey."""
        self.client, self.wallet = client, wallet

    async def owner(self, netuid: int) -> str:
        """Read the subnet's owner coldkey."""
        owner = await self.client.query(("SubtensorModule", "SubnetOwner"), [netuid])
        if not owner:
            msg = f"netuid {netuid} does not exist on this network"
            raise OwnerError(msg)
        return str(owner)

    async def uid(self, netuid: int, hotkey: str) -> int | None:
        """Read the hotkey's UID."""
        value = await self.client.read("uid", hotkey_ss58=hotkey, netuid=netuid)
        return None if value is None else int(value)

    async def burn(self, netuid: int) -> float:
        """Read the registration price in TAO."""
        return float((await self.client.read("burn", netuid=netuid)).tao)

    async def register(self, netuid: int, hotkey: str, max_burn: float) -> str | None:
        """Pay for one registration, never above `max_burn` TAO."""
        import bittensor as bt  # noqa: PLC0415

        intent = bt.BurnedRegister(netuid=netuid, hotkey_ss58=hotkey, max_burn_tao=max_burn)
        try:
            result = await self.client.execute(intent, self.wallet)
            if _dropped(result):
                if await self.uid(netuid, hotkey) is not None:
                    return None
                result = await self.client.execute(intent, self.wallet)
            return _why(result)
        except Exception as exc:  # noqa: BLE001 - one refused registration is reported, the rest go on
            return f"{type(exc).__name__}: {exc}"


def _wallet(name: str, hotkey: str, path: str) -> Wallet:
    import bittensor as bt  # noqa: PLC0415

    return bt.Wallet(name=name, hotkey=hotkey, path=path)


def _hotkeys(name: str, hotkeys: Sequence[str], path: str) -> dict[str, str]:
    return {hk: _wallet(name, hk, path).hotkeypub.ss58_address for hk in hotkeys}


async def _configure(args: argparse.Namespace) -> int:
    import bittensor as bt  # noqa: PLC0415

    wallet = _wallet(args.wallet, args.hotkey, args.wallet_path)
    async with bt.Subtensor(args.network) as client:
        chain = SdkOwner(client, wallet)
        signer = wallet.coldkeypub.ss58_address
        return await configure(chain, args.netuid, signer, dry_run=args.dry_run, say=_say)


async def _register(args: argparse.Namespace) -> int:
    import bittensor as bt  # noqa: PLC0415

    names = [name for name in args.hotkeys.split(",") if name]
    wallet = _wallet(args.wallet, names[0], args.wallet_path)
    hotkeys = _hotkeys(args.wallet, names, args.wallet_path)
    async with bt.Subtensor(args.network) as client:
        chain = SdkRegistrar(client, wallet)
        coldkey = wallet.coldkeypub.ss58_address
        return await register(
            chain, args.netuid, coldkey, hotkeys, max_burn=args.max_burn_tao, say=_say
        )


def _say(line: str) -> None:
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


def _local_wallets(path: Path) -> dict[str, Wallet]:
    """Create the local chain's wallets once, without passwords: they only ever hold dev TAO."""
    hotkeys = {
        LOCAL_OWNER: [LOCAL_VALIDATOR_HOTKEY],
        LOCAL_INDEPENDENT: [LOCAL_VALIDATOR_HOTKEY],
        LOCAL_MINERS: list(PROFILES),
    }
    wallets = {}
    for name, keys in hotkeys.items():
        for hotkey in keys:
            wallet = _wallet(name, hotkey, str(path))
            if not (path / name / "coldkeypub.txt").exists():
                wallet.create_new_coldkey(use_password=False, suppress=True)
            if not (path / name / "hotkeys" / hotkey).exists():
                wallet.create_new_hotkey(use_password=False, suppress=True)
        wallets[name] = _wallet(name, keys[0], str(path))
    return wallets


class Composer(Protocol):
    """The SDK call that turns a call into one another call can carry."""

    async def compose(self, call: object) -> object:
        """Return the call encoded for the chain."""
        ...


def _alice() -> Keypair:
    from bittensor.keyfiles import Keypair  # noqa: PLC0415

    # the standard development account of a local chain, derived from its public dev URI
    return Keypair.create_from_uri("//Alice")


async def narrow_freeze_window(client: Client, alice: Keypair) -> None:
    """Let a local chain take owner changes in most blocks, with its sudo account."""
    import bittensor as bt  # noqa: PLC0415

    window = int(await client.query(("SubtensorModule", "AdminFreezeWindow")) or 0)
    if window <= LOCAL_FREEZE_WINDOW:
        return
    # the SDK's documented way to nest a call: compose it, then wrap it in Sudo
    call = bt.calls.AdminUtils.sudo_set_admin_freeze_window(window=LOCAL_FREEZE_WINDOW)
    inner = await cast("Composer", client).compose(call)
    why = _why(await client.submit_call(bt.calls.Sudo.sudo(call=inner), alice))
    if why is not None:
        msg = f"could not narrow the local chain's freeze window: {why}"
        raise OwnerError(msg)
    _say(f"narrowed the local chain's freeze window from {window} to {LOCAL_FREEZE_WINDOW} blocks")


async def _fund(client: Client, wallets: Mapping[str, Wallet], alice: Keypair) -> None:
    import bittensor as bt  # noqa: PLC0415

    for name, amount in LOCAL_FUNDS.items():
        address = wallets[name].coldkeypub.ss58_address
        balance = await client.read("balance", coldkey_ss58=address)
        if float(balance.tao) < amount / 2:
            result = await client.execute(bt.Transfer(dest_ss58=address, amount_tao=amount), alice)
            if _why(result) is not None:
                msg = f"could not fund {name}: {_why(result)}"
                raise OwnerError(msg)


def _saved_netuid(env_out: Path) -> int | None:
    if not env_out.exists():
        return None
    for line in env_out.read_text(encoding="utf-8").splitlines():
        key, _, value = line.partition("=")
        if key == "NETUID" and value.isdigit():
            return int(value)
    return None


async def _local_subnet(client: Client, owner: Wallet, saved: int | None) -> int:
    import bittensor as bt  # noqa: PLC0415

    coldkey = owner.coldkeypub.ss58_address
    if saved is not None:
        found = await client.query(("SubtensorModule", "SubnetOwner"), [saved])
        if str(found) == coldkey:
            _say(f"reusing netuid {saved}")
            return saved
    result = await client.execute(bt.RegisterSubnet(), owner)
    netuid = result.data.get("netuid") if _why(result) is None else None
    if not isinstance(netuid, int):
        msg = f"could not register a subnet: {_why(result) or result.data}"
        raise OwnerError(msg)
    schedule = await client.read("subnet_start_schedule", netuid=netuid)
    start, head = int(schedule["earliest_start_block"]), int(schedule["current_block"])
    if start > head:
        timeout = (start - head) * await client.block_time() + STALL_SECONDS
        await client.wait_for_block(start, timeout=timeout)
    why = _why(await client.execute(bt.StartCall(netuid=netuid), owner))
    if why is not None:
        msg = f"could not start netuid {netuid}: {why}"
        raise OwnerError(msg)
    _say(f"registered and started netuid {netuid}")
    return netuid


async def _staked(client: Client, wallet: Wallet, netuid: int) -> bool:
    coldkey, hotkey = wallet.coldkeypub.ss58_address, wallet.hotkeypub.ss58_address
    stake = await client.read("stake", coldkey_ss58=coldkey, hotkey_ss58=hotkey, netuid=netuid)
    # the stake is in the subnet's alpha; rao counts either unit
    return stake is not None and int(stake.rao) > 0


async def local_stake(client: Client, wallet: Wallet, netuid: int) -> None:
    """Stake dev TAO on a validator hotkey once, so the chain gives it a validator permit."""
    import bittensor as bt  # noqa: PLC0415

    if await _staked(client, wallet, netuid):
        return
    hotkey = wallet.hotkeypub.ss58_address
    intent = bt.AddStake(hotkey_ss58=hotkey, netuid=netuid, amount_tao=LOCAL_STAKE_TAO)
    result = await client.execute(intent, wallet)
    if _dropped(result):
        if await _staked(client, wallet, netuid):
            return
        result = await client.execute(intent, wallet)
    why = _why(result)
    if why is not None:
        msg = f"could not stake on the independent validator: {why}"
        raise OwnerError(msg)


async def _local_chain(
    wallets: Mapping[str, Wallet], hotkeys: Mapping[str, dict[str, str]], saved: int | None
) -> tuple[int, int]:
    import bittensor as bt  # noqa: PLC0415

    owner, independent = wallets[LOCAL_OWNER], wallets[LOCAL_INDEPENDENT]
    async with bt.Subtensor(LOCAL) as client:
        alice = _alice()
        await _fund(client, wallets, alice)
        await narrow_freeze_window(client, alice)
        netuid = await _local_subnet(client, owner, saved)
        owner_key = owner.coldkeypub.ss58_address
        code = await configure(SdkOwner(client, owner), netuid, owner_key, dry_run=False, say=_say)
        for name in (LOCAL_MINERS, LOCAL_INDEPENDENT):
            wallet = wallets[name]
            step = await register(
                SdkRegistrar(client, wallet),
                netuid,
                wallet.coldkeypub.ss58_address,
                hotkeys[name],
                max_burn=LOCAL_MAX_BURN_TAO,
                say=_say,
            )
            code = max(code, step)
        await local_stake(client, independent, netuid)
    return code, netuid


def _localnet(args: argparse.Namespace) -> int:
    path, env_out = Path(args.wallet_path).resolve(), Path(args.env_out)
    wallets = _local_wallets(path)
    hotkeys = {
        LOCAL_MINERS: _hotkeys(LOCAL_MINERS, PROFILES, str(path)),
        LOCAL_INDEPENDENT: _hotkeys(LOCAL_INDEPENDENT, [LOCAL_VALIDATOR_HOTKEY], str(path)),
    }
    code, netuid = asyncio.run(_local_chain(wallets, hotkeys, _saved_netuid(env_out)))
    owner = wallets[LOCAL_OWNER]
    env_out.parent.mkdir(parents=True, exist_ok=True)
    env_out.write_text(
        "\n".join(
            (
                f"BT_NETWORK={LOCAL}",
                f"NETUID={netuid}",
                f"BT_WALLET_PATH={path}",
                f"OWNER_WALLET={LOCAL_OWNER}",
                f"OWNER_HOTKEY={LOCAL_VALIDATOR_HOTKEY}",
                f"MINER_WALLET={LOCAL_MINERS}",
                f"INDEPENDENT_WALLET={LOCAL_INDEPENDENT}",
                f"INDEPENDENT_HOTKEY={LOCAL_VALIDATOR_HOTKEY}",
                f"COORDINATOR_HOTKEY={owner.hotkeypub.ss58_address}",
                f"POOL_DIR={args.pool_dir}",
                "",
            )
        ),
        encoding="utf-8",
    )
    _say(f"wrote {env_out}")
    return code


def parser() -> argparse.ArgumentParser:
    """Return the command line of this module."""
    wallets = str(Path.home() / ".bittensor" / "wallets")
    top = argparse.ArgumentParser(prog="python -m winnow.subnet.owner", description=__doc__)
    sub = top.add_subparsers(dest="command", required=True)
    conf = sub.add_parser("configure", help="set mechanisms, emission, collateral and identity")
    reg = sub.add_parser("register", help="register the reference miners' hotkeys")
    for command in (conf, reg):
        command.add_argument("--network", required=True, help="test, finney or a ws:// URL")
        command.add_argument("--netuid", type=int, required=True)
        command.add_argument("--wallet", required=True, help="the coldkey that signs")
        command.add_argument("--wallet-path", default=wallets)
    conf.add_argument("--hotkey", default="default", help="any hotkey of the owner's wallet")
    conf.add_argument("--dry-run", action="store_true", help="print the changes, sign nothing")
    reg.add_argument("--hotkeys", default=",".join(PROFILES), help="comma-separated names")
    reg.add_argument("--max-burn-tao", type=float, required=True, help="most to pay for each")
    local = sub.add_parser("localnet", help="start a subnet on the local chain, with dev wallets")
    local.add_argument("--wallet-path", default=".state/localnet/wallets")
    local.add_argument("--env-out", default=".state/localnet/subnet.env")
    local.add_argument(
        "--pool-dir", default="data/sn13-sample", help="the pool the coordinator draws from"
    )
    keys = sub.add_parser("api-key", help="make, revoke or list the clients' API keys")
    keys.add_argument("action", choices=("new", "revoke", "list"))
    keys.add_argument("name", nargs="?", help="who the key is for (new and revoke)")
    keys.add_argument(
        "--keys-path",
        default=os.environ.get("API_KEYS_PATH") or ".state/api_keys.json",
        help="the coordinator's API_KEYS_PATH",
    )
    return top


def _api_key(args: argparse.Namespace) -> int:
    from winnow.subnet.api_keys import KeyBook  # noqa: PLC0415 - only this command needs it

    book = KeyBook(Path(args.keys_path))
    if args.action == "list":
        for name in book.names():
            _say(name)
        return 0
    if not args.name:
        sys.stderr.write(f"api-key {args.action} needs the key's name\n")
        return STOPPED
    if args.action == "new":
        key = book.new(args.name)
        # the only time the key is shown: hand it to the client, it is not stored
        _say(f"API key for {args.name} (shown once): {key}")
        return 0
    if not book.revoke(args.name):
        sys.stderr.write(f"no key named {args.name}\n")
        return STOPPED
    _say(f"revoked the key of {args.name}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run one command; return its exit code."""
    args = parser().parse_args(argv)
    try:
        if args.command == "api-key":
            return _api_key(args)
        if args.command == "localnet":
            return _localnet(args)
        run = _configure if args.command == "configure" else _register
        return asyncio.run(run(args))
    except Exception as exc:  # noqa: BLE001 - an unreachable chain or an unusable wallet stops it
        sys.stderr.write(f"stopped: {type(exc).__name__}: {exc}\n")
        return STOPPED


if __name__ == "__main__":
    raise SystemExit(main())
