# Send a batch

The `winnow` command sends a batch of text to a Winnow subnet, waits for the round that curates it, and checks the receipt on your own machine. You need an API key and the service address from the subnet's operator. You need no wallet, no TAO and no Bittensor account.

It runs on Windows, macOS and Linux. It talks to the service with Python's standard library only, so it does not install the Bittensor SDK.

## Install

```bash
git clone https://github.com/JaDi03/winnow.git
cd winnow
uv sync --locked
uv run winnow --help
```

This needs [uv](https://docs.astral.sh/uv/getting-started/installation/). uv installs Python 3.12 for the project by itself.

## Log in

```bash
uv run winnow login http://<service address>:8090
```

Paste the key when it asks. It is not shown while you type, and the command never prints it. It is saved in `%APPDATA%\winnow\config.json` on Windows, inside your own profile folder. Elsewhere it goes to `~/.config/winnow/config.json` (or under `XDG_CONFIG_HOME` when it is set), readable only by your user.

## Your batch

A JSONL file with one object a line, or a CSV file with a header. Each row has `text`, and may have `label` and `source`. Each text is at most 10,000 characters.

- Type A is labeled text: every row needs a label, with at least two different labels. The file needs at least 1,111 rows, so that 1,000 are left after the exam you keep, and at most 7,747.
- Type B is unlabeled text for a domain of the service's catalog. Labels are dropped before sending. The file needs from 1,000 to 5,578 rows.

The upper limits come from what one curator's answer can hold on chain: 6,160 positions, for your rows plus the canaries the validator adds. On top of that, the rows, the canaries and, in type B, the domain's examples must fit in the 4 MiB task a curator reads. A batch of long texts can hit that limit first, and the service then answers that it is too large.

`source` is any name you give a part of your batch, such as the feed it came from. The receipt tells you how much each source was worth.

## Send it

```bash
uv run winnow audit batch.jsonl --type A --size 500
```

`--size` is how many rows you want back. For type B, add the domain:

```bash
uv run winnow domains
uv run winnow audit batch.jsonl --type B --domain r/AITAH --size 500
```

Before anything leaves your machine, the command tells you that anonymous miners will see the rows you send, and shows a reference price of $5 for every 100,000 rows. Nothing is charged with an API key. Type `yes` to send, or pass `--yes`.

In type A, the command first sets aside 10% of your rows, drawn at random on your machine, as your own exam, and never sends them. Once you accept, and just before sending, it writes that exam to `batch.winnow/exam.jsonl` and what it sends to `batch.winnow/sent.jsonl`. If the service refuses the batch, the command removes both, and the next try reads your file again. If the service's answer never arrives, the next try sends the same rows with the same exam kept back, so no row of your exam reaches the service.

## What the service does with it

Your batch takes the next round of the subnet. A round lasts 170 blocks, about 34 minutes on testnet, and the command asks once a minute how it is going.

In type A, the validator seals 20% of what you sent as a reserve before the round opens, and the curators see the rest. When the round closes, a public drand pulse draws half of that reserve as the exam that scores the curators, so no curator can know it in advance. In type B, the curators see all your rows, and the exam comes from the service's own rows of that domain, drawn the same way.

Only the curators of your round and the validators with a permit on the subnet see your rows. The round's line in the public registry carries no rows, only hotkeys and numbers. No poisoner's recipe ever enters a round with your data. The service deletes your rows at the first round that starts a week after your job ends.

## What you get back

When the round closes, the command saves into `batch.winnow/`:

- `coreset.jsonl`: the rows of your batch that the best curator of the round picked, the subset to train on. The canaries the validator added are never in it, even when the pick let some in;
- `receipt.json`: that curator's score, the gain over random picks of the same size, what the hygiene layers caught (duplicates, canaries, leaks) and the value of each source;
- `round.json`: that curator's view of the round, everything needed to recompute the receipt;
- `published.json`: the round as the coordinator published it when it closed.

It then recomputes the receipt from `round.json`. It also checks that `published.json` holds exactly the rows you sent, rebuilds the whole round from it, scores every curator again, and checks that the receipt and the view it got are the ones that file gives. It prints whether every number matches. In type A it also scores the subset on your own exam, against 8 random picks of the same size from what you sent, and prints that under `your_exam`.

There is no subset when the best curator's pick does not beat random picks of its size by more than their noise, or when it is refused. A pick is refused when it breaks its size or its token budget, or lets in exact duplicates, spam or leaks. The report then says why under `no_coreset`, and the command exits with 1.

The command cannot read the chain, since it does not install the subnet's SDK. On Linux or WSL with the `subnet` extra, the two commands it prints under `chain_check` compare `published.json` with what the chain holds for your round: its header, the drand pulses, the secret and each curator's answer. Replace `NETWORK` with the subnet's network (`test`, `finney` or a `ws://` address). With that, you check your round without trusting the coordinator.

If the command stops while it waits, start it again with the job id it printed:

```bash
uv run winnow audit batch.jsonl --size 500 --job <job id>
```

A round that cannot finish, or a restart of the coordinator during it, puts your job back in the queue once. If the second try fails too, the command says so, and you send the batch again: it sends the same rows and keeps the same exam. If you changed the file since, or the type, it refuses and asks you to put the batch back or send the new one from another folder with `--out`.

## Check anything yourself

```bash
uv run winnow verify batch.winnow/round.json batch.winnow/receipt.json
uv run winnow verify --round 3 --server http://<service address>:8090
uv run winnow verify --all --server http://<service address>:8090
```

The first recomputes a receipt. The other two download the rounds the subnet published and recompute every score, checking each one against its line in the registry. They check the file, not the chain: comparing it with what the chain revealed needs `python -m winnow.subnet.recompute`, which runs on Linux or WSL with the `subnet` extra ([Run the subnet](run-the-subnet.md)). Client rounds are not public, so `--all` skips them and says so.

Every command exits with 0 when the numbers match. It exits with 1 when they do not, when a job fails, when the round gave no subset or when you do not accept the notice, and with 2 when an input, the service's answer or the connection did not work.

## Limits

- The key and your rows travel over plain HTTP, since the chain publishes only an address and a port. Anyone on the network path between you and the service can read them.
- A curator can tell a client round from a synthetic one. Client rounds are scored with the same formula and weigh the same, so knowing gives it nothing.
- Payment with gamma or x402 is not built. A client uses a key the operator makes.
