from __future__ import annotations

import asyncio
from dataclasses import dataclass, field, replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import pytest

from winnow.subnet.api_keys import KeyBook
from winnow.subnet.owner import (
    DONE,
    EMISSION,
    HYPERPARAMETERS,
    IDENTITY,
    LOCAL_FREEZE_WINDOW,
    MAX_UIDS,
    MECHANISM_SPLIT,
    REFUSED,
    STOPPED,
    U64_MAX,
    Change,
    OwnerError,
    SdkRegistrar,
    SubnetState,
    configure,
    local_stake,
    main,
    narrow_freeze_window,
    parser,
    register,
)
from winnow.subnet.settings import PROFILES, SPEC_VERSION

if TYPE_CHECKING:
    from collections.abc import Coroutine
    from pathlib import Path

    from bittensor import Wallet
    from bittensor.client import Client
    from bittensor.keyfiles import Keypair

NETUID, OWNER, MINERS = 831, "owner-coldkey", "miners-coldkey"
# NetUID 831 on testnet as read at block 8,785,226, before any change
TESTNET = SubnetState(
    owner=OWNER,
    max_uids=256,
    mechanisms=1,
    split=(),
    emission=(
        0,
        0,
        3_320_329_489_486_196_244,
        7_563_207_292_111_677_685,
        7_563_207_292_111_677_686,
    ),
    gamma=0,
    min_validator=7_062_511_807_700_664_320,
    hyperparameters={
        "commit_reveal_weights_enabled": 1,
        "liquid_alpha_enabled": 0,
        "collateral_lock_share": 0,
        "collateral_drain_ratio": 2**64,
        "weights_version": 0,
        "yuma_version": 3,
        "tempo": 360,
    },
    identity={},
)
ALL_WRITES = [
    "max_allowed_uids",
    "mechanism_count",
    "mechanism_emission_split",
    "emission_weights",
    "liquid_alpha_enabled",
    "collateral_lock_share",
    "weights_version",
    "identity",
]


def run[T](coroutine: Coroutine[object, object, T]) -> T:
    return asyncio.run(coroutine)


def applied(state: SubnetState, change: Change) -> SubnetState:
    """Return the state after the chain accepts a change."""
    wanted = change.wanted
    if change.kind == "uids" and isinstance(wanted, int):
        return replace(state, max_uids=wanted)
    if change.kind == "mechanisms" and isinstance(wanted, int):
        # a new count resets the split, as the chain does
        return replace(state, mechanisms=wanted, split=())
    if change.kind == "split" and isinstance(wanted, list):
        return replace(state, split=tuple(wanted))
    if change.kind == "emission" and isinstance(wanted, list):
        return replace(state, emission=tuple(wanted))
    if change.kind == "identity" and isinstance(wanted, dict):
        return replace(state, identity={k: str(v) for k, v in wanted.items()})
    assert isinstance(wanted, int)
    name = "yuma_version" if change.name == "yuma3_enabled" else change.name
    value = 3 if change.name == "yuma3_enabled" else wanted
    return replace(state, hyperparameters={**state.hyperparameters, name: value})


@dataclass
class FakeOwner:
    """A subnet that applies each accepted change, refuses the named ones and may be frozen."""

    now: SubnetState
    refuse: dict[str, str] = field(default_factory=dict)
    frozen_checks: int = 0
    writes: list[str] = field(default_factory=list)
    epochs: int = 0

    async def state(self, netuid: int) -> SubnetState:
        """Return the subnet as it is now."""
        assert netuid == NETUID
        return self.now

    async def frozen(self, netuid: int) -> bool:
        """Say frozen for the first `frozen_checks` checks."""
        assert netuid == NETUID
        if self.frozen_checks:
            self.frozen_checks -= 1
            return True
        return False

    async def next_epoch(self, netuid: int) -> None:
        """Count the epochs waited for."""
        assert netuid == NETUID
        self.epochs += 1

    async def write(self, netuid: int, change: Change) -> str | None:
        """Refuse the named changes and apply the others."""
        assert netuid == NETUID
        if change.name in self.refuse:
            return self.refuse[change.name]
        self.writes.append(change.name)
        self.now = applied(self.now, change)
        return None


def configured(chain: FakeOwner, *, signer: str = OWNER, dry_run: bool = False) -> tuple[int, str]:
    lines: list[str] = []
    code = run(configure(chain, NETUID, signer, dry_run=dry_run, say=lines.append))
    return code, "\n".join(lines)


def test_winnow_settings_are_75_25_and_0_10_0_40_0_50() -> None:
    assert sum(MECHANISM_SPLIT) == 65_535
    assert round(MECHANISM_SPLIT[1] / 65_535, 4) == 0.25
    assert sum(EMISSION) == U64_MAX
    assert [round(part / U64_MAX, 12) for part in EMISSION] == [0, 0, 0.1, 0.4, 0.5]
    assert HYPERPARAMETERS["weights_version"] == SPEC_VERSION
    assert MAX_UIDS * 2 == 256


def test_a_fresh_subnet_gets_every_setting_and_a_second_run_writes_nothing() -> None:
    chain = FakeOwner(TESTNET)
    assert configured(chain)[0] == DONE
    assert chain.writes == ALL_WRITES
    assert chain.now.identity == IDENTITY
    code, said = configured(chain)
    assert (code, chain.writes) == (DONE, ALL_WRITES)
    assert "already has Winnow's settings" in said


def test_a_dry_run_shows_the_changes_and_signs_nothing() -> None:
    chain = FakeOwner(TESTNET)
    code, said = configured(chain, dry_run=True)
    assert (code, chain.writes) == (DONE, [])
    assert "to set mechanism_count: 1 -> 2" in said
    assert "to set collateral_lock_share: 0 -> 32768" in said


@pytest.mark.parametrize(
    ("state", "signer", "reason"),
    [
        (TESTNET, "someone-else", "does not own this subnet"),
        (replace(TESTNET, gamma=1), OWNER, "gamma shares"),
        (replace(TESTNET, min_validator=EMISSION[3] + 1), OWNER, "validator share above 0.4000"),
        (replace(TESTNET, hyperparameters={}), OWNER, "no hyperparameter"),
    ],
)
def test_it_stops_before_signing_anything(state: SubnetState, signer: str, reason: str) -> None:
    chain = FakeOwner(state)
    code, said = configured(chain, signer=signer)
    assert (code, chain.writes) == (STOPPED, [])
    assert reason in said


@pytest.mark.parametrize(
    ("refused", "not_tried"),
    [
        ("max_allowed_uids", ["mechanism_count", "mechanism_emission_split"]),
        ("mechanism_count", ["mechanism_emission_split"]),
    ],
)
def test_a_refused_step_skips_what_needs_it_and_a_rerun_finishes(
    refused: str, not_tried: list[str]
) -> None:
    chain = FakeOwner(TESTNET, refuse={refused: "TxRateLimitExceeded"})
    code, said = configured(chain)
    assert code == REFUSED
    assert f"refused {refused}: TxRateLimitExceeded" in said
    assert chain.writes == [name for name in ALL_WRITES if name not in {refused, *not_tried}]
    chain.refuse = {}
    assert configured(chain)[0] == DONE
    assert chain.writes[-len(not_tried) - 1 :] == [refused, *not_tried]


def test_a_refused_hyperparameter_is_shown_and_the_rest_still_go() -> None:
    chain = FakeOwner(TESTNET, refuse={"liquid_alpha_enabled": "AdminActionProhibited"})
    code, said = configured(chain)
    assert code == REFUSED
    assert "refused liquid_alpha_enabled: AdminActionProhibited" in said
    assert chain.writes == [name for name in ALL_WRITES if name != "liquid_alpha_enabled"]


def test_it_waits_for_the_next_epoch_inside_the_freeze_window() -> None:
    chain = FakeOwner(TESTNET, frozen_checks=1)
    code, said = configured(chain)
    assert (code, chain.epochs, chain.writes) == (DONE, 1, ALL_WRITES)
    assert "waiting for the next epoch" in said


def test_an_identity_keeps_the_fields_winnow_does_not_set() -> None:
    chain = FakeOwner(replace(TESTNET, identity={"subnet_contact": "ops@example.com"}))
    assert configured(chain)[0] == DONE
    assert chain.now.identity == {**IDENTITY, "subnet_contact": "ops@example.com"}


def test_yuma_3_is_turned_on_when_the_chain_runs_an_older_one() -> None:
    older = {**TESTNET.hyperparameters, "yuma_version": 2}
    chain = FakeOwner(replace(TESTNET, hyperparameters=older))
    assert configured(chain)[0] == DONE
    assert "yuma3_enabled" in chain.writes


@dataclass
class FakeRegistrar:
    """A subnet with some hotkeys on it and a registration price."""

    price: float
    uids: dict[str, int] = field(default_factory=dict)
    refuse: dict[str, str] = field(default_factory=dict)
    paid: list[tuple[str, float]] = field(default_factory=list)

    async def owner(self, netuid: int) -> str:
        """Return the owner's coldkey."""
        assert netuid == NETUID
        return OWNER

    async def uid(self, netuid: int, hotkey: str) -> int | None:
        """Return the hotkey's UID, if it has one."""
        assert netuid == NETUID
        return self.uids.get(hotkey)

    async def burn(self, netuid: int) -> float:
        """Return the registration price."""
        assert netuid == NETUID
        return self.price

    async def register(self, netuid: int, hotkey: str, max_burn: float) -> str | None:
        """Refuse the named hotkeys and give the others the next UID."""
        assert netuid == NETUID
        if hotkey in self.refuse:
            return self.refuse[hotkey]
        self.paid.append((hotkey, max_burn))
        self.uids[hotkey] = len(self.uids) + 1
        return None


HOTKEYS = {name: f"hk-{name}" for name in PROFILES}


def registered(chain: FakeRegistrar, coldkey: str, max_burn: float) -> tuple[int, str]:
    lines: list[str] = []
    code = run(register(chain, NETUID, coldkey, HOTKEYS, max_burn=max_burn, say=lines.append))
    return code, "\n".join(lines)


def test_miners_under_the_owner_coldkey_are_never_registered() -> None:
    chain = FakeRegistrar(price=0.0065)
    code, said = registered(chain, OWNER, 0.1)
    assert (code, chain.paid) == (STOPPED, [])
    assert "its emission is burned" in said


def test_registered_hotkeys_are_skipped_and_the_rest_pay_at_most_the_cap() -> None:
    chain = FakeRegistrar(price=0.0065, uids={"hk-skilled": 1})
    code, said = registered(chain, MINERS, 0.1)
    assert code == DONE
    assert "skilled is already registered as UID 1" in said
    assert chain.paid == [(f"hk-{name}", 0.1) for name in PROFILES if name != "skilled"]
    assert registered(chain, MINERS, 0.1)[0] == DONE
    assert len(chain.paid) == len(PROFILES) - 1


def test_a_price_over_the_cap_is_never_sent() -> None:
    chain = FakeRegistrar(price=0.2)
    code, said = registered(chain, MINERS, 0.1)
    assert (code, chain.paid) == (REFUSED, [])
    assert "a registration costs 0.2 TAO, over --max-burn-tao" in said


def test_a_refused_registration_is_shown_and_the_rest_go() -> None:
    chain = FakeRegistrar(price=0.0065, refuse={"hk-cheater": "RegistrationPriceLimitExceeded"})
    code, said = registered(chain, MINERS, 0.1)
    assert code == REFUSED
    assert "refused cheater: RegistrationPriceLimitExceeded" in said
    assert len(chain.paid) == len(PROFILES) - 1


def test_the_localnet_command_takes_no_network() -> None:
    with pytest.raises(SystemExit):
        parser().parse_args(["localnet", "--network", "test"])
    assert parser().parse_args(["localnet"]).command == "localnet"


def test_a_local_chain_draws_from_the_sample_pool_by_default() -> None:
    assert parser().parse_args(["localnet"]).pool_dir == "data/sn13-sample"


def test_winnow_raw_values_are_what_the_sdk_writes() -> None:
    pytest.importorskip("bittensor")
    from bittensor import emission_weights  # noqa: PLC0415 - installed with the subnet extra
    from bittensor.hyperparams import to_raw  # noqa: PLC0415

    human: dict[str, bool | float | int] = {
        "commit_reveal_weights_enabled": True,
        "liquid_alpha_enabled": True,
        "collateral_lock_share": 0.5,
        "collateral_drain_ratio": 1.0,
        "weights_version": SPEC_VERSION,
    }
    assert {name: to_raw(name, value) for name, value in human.items()} == HYPERPARAMETERS
    assert to_raw("max_allowed_uids", MAX_UIDS) == MAX_UIDS
    # the miner slot takes what rounding leaves, so the five still sum to one
    shares = [emission_weights.parse_share(s) for s in ("0", "0", "0.10", "0.40")]
    assert list(EMISSION[:4]) == shares
    assert emission_weights.validate(list(EMISSION)) == []


def answer(error: str | None) -> SimpleNamespace:
    """Return a chain result: a success, or a refusal with the error's name."""
    if error is None:
        return SimpleNamespace(success=True, message="Success", error=None)
    return SimpleNamespace(
        success=False, message=f"refused: {error}", error=SimpleNamespace(name=error)
    )


WALLET = SimpleNamespace(
    coldkeypub=SimpleNamespace(ss58_address="coldkey"),
    hotkeypub=SimpleNamespace(ss58_address="hotkey"),
)


@dataclass
class FakeSdk:
    """The SDK client calls of the owner commands, answered in order."""

    answers: list[SimpleNamespace]
    uid: int | None = None
    stake_rao: int = 0
    window: int = 10
    lands: bool = False
    sent: list[object] = field(default_factory=list)

    async def execute(self, intent: object, _wallet: object) -> SimpleNamespace:
        """Record a signed intent and give the next answer; a landed one leaves stake."""
        self.sent.append(intent)
        if self.lands:
            self.stake_rao = 1
        return self.answers.pop(0)

    async def submit_call(self, call: object, _signer: object) -> SimpleNamespace:
        """Record a signed raw call and give the next answer."""
        self.sent.append(call)
        return self.answers.pop(0)

    async def compose(self, call: object) -> object:
        """Return the call as it is: the fake chain reads it back unencoded."""
        return call

    async def query(self, _item: tuple[str, str], _params: object = None) -> int:
        """Return the chain's freeze window."""
        return self.window

    async def read(self, name: str, **_params: object) -> object:
        """Return the hotkey's UID, or its stake in the subnet's alpha."""
        from bittensor.balance import Balance  # noqa: PLC0415 - installed with the subnet extra

        return self.uid if name == "uid" else Balance.from_rao(self.stake_rao, netuid=NETUID)


def sdk_registered(sdk: FakeSdk) -> str | None:
    registrar = SdkRegistrar(cast("Client", sdk), cast("Wallet", WALLET))
    return run(registrar.register(NETUID, "hotkey", 0.1))


def test_a_registration_the_pool_dropped_is_signed_again() -> None:
    pytest.importorskip("bittensor")
    sdk = FakeSdk([answer("Invalid"), answer(None)])
    assert sdk_registered(sdk) is None
    assert len(sdk.sent) == 2


def test_a_dropped_registration_that_went_through_is_not_paid_again() -> None:
    pytest.importorskip("bittensor")
    sdk = FakeSdk([answer("Invalid")], uid=7)
    assert sdk_registered(sdk) is None
    assert len(sdk.sent) == 1


def test_a_retracted_registration_is_not_signed_again() -> None:
    # a retracted transaction may still land in another block
    pytest.importorskip("bittensor")
    sdk = FakeSdk([answer("Retracted")])
    assert sdk_registered(sdk) == "refused: Retracted"
    assert len(sdk.sent) == 1


def test_the_local_stake_reads_alpha_and_signs_a_dropped_stake_again() -> None:
    pytest.importorskip("bittensor")
    dropped = FakeSdk([answer("Dropped"), answer(None)])
    run(local_stake(cast("Client", dropped), cast("Wallet", WALLET), NETUID))
    assert len(dropped.sent) == 2
    went_through = FakeSdk([answer("Dropped")], lands=True)
    run(local_stake(cast("Client", went_through), cast("Wallet", WALLET), NETUID))
    assert len(went_through.sent) == 1
    staked = FakeSdk([], stake_rao=5)
    run(local_stake(cast("Client", staked), cast("Wallet", WALLET), NETUID))
    assert staked.sent == []


def test_the_local_freeze_window_is_narrowed_once_with_sudo() -> None:
    pytest.importorskip("bittensor")
    alice = cast("Keypair", "alice")
    sdk = FakeSdk([answer(None)])
    run(narrow_freeze_window(cast("Client", sdk), alice))
    [call] = sdk.sent
    assert (getattr(call, "module", None), getattr(call, "function", None)) == ("Sudo", "sudo")
    inner = getattr(call, "params", {})["call"]
    assert inner.params == {"window": LOCAL_FREEZE_WINDOW}
    narrow = FakeSdk([], window=LOCAL_FREEZE_WINDOW)
    run(narrow_freeze_window(cast("Client", narrow), alice))
    assert narrow.sent == []
    refused = FakeSdk([answer("BadOrigin")])
    with pytest.raises(OwnerError, match="freeze window: refused: BadOrigin"):
        run(narrow_freeze_window(cast("Client", refused), alice))


def test_the_operator_makes_lists_and_revokes_a_clients_key(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    keys = ["--keys-path", str(tmp_path / "keys.json")]
    assert main(["api-key", "new", "ana", *keys]) == 0
    shown = capsys.readouterr().out
    key = shown.rsplit(" ", 1)[-1].strip()
    assert "shown once" in shown
    assert KeyBook(tmp_path / "keys.json").check(key) == "ana"
    assert main(["api-key", "list", *keys]) == 0
    assert capsys.readouterr().out == "ana\n"
    assert main(["api-key", "revoke", "ana", *keys]) == 0
    assert KeyBook(tmp_path / "keys.json").check(key) is None
    assert main(["api-key", "revoke", "ana", *keys]) == STOPPED
    assert main(["api-key", "new", *keys]) == STOPPED
