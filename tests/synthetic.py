"""Write small synthetic logs in the exact Loghub line formats (for tests and smoke runs).

    python tests/synthetic.py data_synth/raw

BGL gets drift like the real one: some templates, components and alert types only appear
late in the file, so the chronological and template-disjoint splits see unseen messages.
"""
from __future__ import annotations

import random
import sys
from datetime import datetime, timedelta
from pathlib import Path

# (component, level, alert, template); {n} number, {h} hex, {ip} address, {node} node id
BGL_T = [
    ("KERNEL", "INFO", "-", "instruction cache parity error corrected"),
    ("KERNEL", "INFO", "-", "generating core.{n}"),
    ("KERNEL", "INFO", "-", "CE sym {n}, at {h}, mask {h}"),
    ("KERNEL", "INFO", "-", "{n} double-hummer alignment exceptions"),
    ("KERNEL", "INFO", "-", "total of {n} ddr error(s) detected and corrected"),
    ("APP", "FATAL", "APPREAD", "ciod: failed to read message prefix on control stream (CioStream socket to {ip}"),
    ("APP", "FATAL", "APPSEV", "ciod: Error reading message prefix after LOAD_MESSAGE on CioStream socket to {ip}"),
    ("KERNEL", "FATAL", "KERNDTLB", "data TLB error interrupt"),
    ("KERNEL", "FATAL", "KERNSTOR", "data storage interrupt"),
    ("KERNEL", "SEVERE", "-", "machine check interrupt (bit={h}): L2 dcache unit read return parity error"),
    ("MMCS", "ERROR", "-", "idoproxydb hit ASSERT condition: ASSERT expression={n}"),
    ("DISCOVERY", "WARNING", "-", "Node card VPD check: {node} node in processor card slot {n} do not match."),
    ("DISCOVERY", "ERROR", "-", "Problem communicating with service card, ido chip: {h}"),
    ("HARDWARE", "WARNING", "-", "EndServiceAction {n} performed upon {node} by EnableNode"),
    ("KERNEL", "INFO", "KERNPROG", "program interrupt"),
    ("KERNEL", "INFO", "-", "program interrupt"),  # same text, two alert labels (ambiguity)
]
BGL_LATE = [  # only in the last part of the file: unseen under C
    ("MONITOR", "FAILURE", "MONILL", "monitor caught java.lang.IllegalStateException: while executing CONTROL Operation"),
    ("KERNEL", "FATAL", "KERNTLBE", "instruction TLB error interrupt"),
    ("LINKCARD", "FATAL", "LINKBLL", "Link PGOOD error latched on link card {node}"),
    ("KERNEL", "SEVERE", "-", "rts panic! - stopping execution at {h}"),
    ("APP", "FATAL", "APPTO", "ciod: Message code {n} is not {n} or 4222 on CioStream socket to {ip}"),
]

HDFS_T = [
    ("INFO", "dfs.DataNode$DataXceiver", "Receiving block {blk} src: /{ip}:{port} dest: /{ip}:50010"),
    ("INFO", "dfs.FSNamesystem", "BLOCK* NameSystem.allocateBlock: /user/root/rand/_temporary/part-{n}. {blk}"),
    ("INFO", "dfs.DataNode$PacketResponder", "PacketResponder {n} for block {blk} terminating"),
    ("INFO", "dfs.DataNode$PacketResponder", "Received block {blk} of size {n} from /{ip}"),
    ("INFO", "dfs.FSNamesystem", "BLOCK* NameSystem.addStoredBlock: blockMap updated: {ip}:50010 is added to {blk} size {n}"),
]
HDFS_BAD = [("WARN", "dfs.DataNode$DataXceiver", "{ip}:50010:Got exception while serving {blk} to /{ip}:"),
            ("INFO", "dfs.DataNode", "Deleting block {blk} file /mnt/hadoop/dfs/data/current/subdir{n}/{blk}")]

OS_T = [
    ("nova-api", "INFO", "nova.osapi_compute.wsgi.server",
     '{ip} "GET /v2/{h32}/servers/detail HTTP/1.1" status: 200 len: {n} time: {f}'),
    ("nova-compute", "INFO", "nova.compute.manager", "[instance: {uuid}] Took {f} seconds to build instance."),
    ("nova-compute", "INFO", "nova.virt.libvirt.imagecache", "image {uuid} at (/var/lib/nova/instances/_base/{h40}): checking"),
    ("nova-compute", "WARNING", "nova.compute.manager", "[instance: {uuid}] Instance shutdown by itself. Calling the stop API."),
    ("nova-scheduler", "INFO", "nova.scheduler.host_manager", "Successfully synced instances from host 'cp-{n}.slowvm1.tcloud-pg0.utah.cloudlab.us'."),
    ("nova-compute", "ERROR", "nova.compute.manager", "[instance: {uuid}] Unexpected error while running command."),
]

TICKET_Q = ["Technical Support", "Billing and Payments", "Product Support", "IT Support", "Returns and Exchanges"]
TICKET_WORDS = {
    "Technical Support": "server crash outage error login failed restart database",
    "Billing and Payments": "invoice charge refund payment card billed twice subscription",
    "Product Support": "feature product broken update version install configure",
    "IT Support": "laptop vpn password account access network printer",
    "Returns and Exchanges": "return exchange package damaged order shipping replacement",
}


def _fill(t: str, r: random.Random) -> str:
    hx = lambda k: "".join(r.choice("0123456789abcdef") for _ in range(k))
    rep = {
        "{n}": lambda: str(r.randint(0, 99999)), "{f}": lambda: f"{r.uniform(0, 60):.2f}",
        "{h}": lambda: "0x" + hx(8), "{h32}": lambda: hx(32), "{h40}": lambda: hx(40),
        "{ip}": lambda: f"10.{r.randint(0, 255)}.{r.randint(0, 255)}.{r.randint(1, 254)}",
        "{port}": lambda: str(r.randint(1024, 65535)),
        "{node}": lambda: f"R{r.randint(0, 77):02d}-M{r.randint(0, 1)}-N{r.randint(0, 15)}",
        "{uuid}": lambda: f"{hx(8)}-{hx(4)}-{hx(4)}-{hx(4)}-{hx(12)}",
    }
    for k, f in rep.items():
        while k in t:
            t = t.replace(k, f(), 1)
    return t


_VOCAB = ("node card link torus receiver sender error fatal parity memory controller retry timeout "
          "kernel panic socket cache detected corrected failed lost rts bus clock voltage fan "
          "temperature service action boot image job ciod").split()
_LEVELS = {"INFO": "-", "WARNING": "-", "SEVERE": "-", "ERROR": "-", "FATAL": "APP", "FAILURE": "MON"}


def bgl_templates(r: random.Random, k: int = 140):
    """Extra generated templates so template-disjoint splits have something to hold out.
    Component is a function of the first word; severity of the last two words."""
    comps = ["KERNEL", "APP", "MMCS", "DISCOVERY", "HARDWARE", "LINKCARD", "BGLMASTER", "CMCS"]
    out = []
    for i in range(k):
        words = r.sample(_VOCAB, r.randint(4, 8))
        comp = comps[_VOCAB.index(words[0]) % len(comps)]
        lvl = list(_LEVELS)[(_VOCAB.index(words[-1]) + _VOCAB.index(words[-2])) % 6]
        alert = "-" if lvl in ("INFO", "WARNING") or r.random() < .5 else f"{comp[:4]}{lvl[:3]}"
        slots = r.sample(range(len(words) + 1), r.randint(0, 2))
        for s_ in sorted(slots, reverse=True):
            words.insert(s_, r.choice(["{n}", "{h}", "{ip}", "{node}"]))
        out.append((comp, lvl, alert, " ".join(words)))
    return out


def write_bgl(path: Path, n: int, r: random.Random):
    t0 = datetime(2005, 6, 3, 15, 42, 50)
    extra = bgl_templates(r)
    weights = [400, 50, 60, 20, 30, 15, 5, 8, 6, 10, 6, 6, 4, 4, 2, 3] + [r.choice([.2, .5, 1, 2]) for _ in extra]
    with open(path, "w") as f:
        for i in range(n):
            late = i > 0.82 * n and r.random() < 0.3
            comp, lvl, alert, tmpl = (r.choice(BGL_LATE) if late else r.choices(BGL_T + extra, weights)[0])
            ts = t0 + timedelta(seconds=i * 7)
            node = f"R{r.randint(0, 77):02d}-M{r.randint(0, 1)}-N{r.randint(0, 15)}-C:J{r.randint(2, 17):02d}-U{r.randint(1, 11):02d}"
            f.write(f"{alert} {int(ts.timestamp())} {ts:%Y.%m.%d} {node} {ts:%Y-%m-%d-%H.%M.%S}.{r.randint(0, 999999):06d} "
                    f"{node} RAS {comp} {lvl} {_fill(tmpl, r)}\n")
        f.write("- 1117838570 2005.06.03 R02-M1-N0 2005-06-03-15.42.50.675872 R02-M1-N0 RAS KERNEL INFO\n")  # empty msg
        f.write("garbage line\n")


def write_hdfs(raw: Path, n_blocks: int, r: random.Random):
    lines, labels = [], []
    for b in range(n_blocks):
        blk = f"blk_{'-' if r.random() < .5 else ''}{r.randint(10**17, 10**18)}"
        bad = r.random() < 0.05
        start = r.randint(0, 50_000)
        seq = [0, 1, 2, 2, 3, 4] + ([r.choice([0, 1])] if bad else [])
        for j, k in enumerate(seq):
            lvl, comp, t = (HDFS_BAD[k] if bad and j == len(seq) - 1 else HDFS_T[k])
            lines.append((start + j * 3, lvl, comp, _fill(t.replace("{blk}", blk), r)))
        labels.append((blk, "Anomaly" if bad else "Normal"))
    lines.sort(key=lambda x: x[0])
    t0 = datetime(2008, 11, 9, 20, 36, 15)
    with open(raw / "HDFS.log", "w") as f:
        for s, lvl, comp, msg in lines:
            ts = t0 + timedelta(seconds=s)
            f.write(f"{ts:%y%m%d} {ts:%H%M%S} {r.randint(13, 30000)} {lvl} {comp}: {msg}\n")
    with open(raw / "anomaly_label.csv", "w") as f:
        f.write("BlockId,Label\n" + "".join(f"{b},{l}\n" for b, l in labels))


def write_openstack(raw: Path, n: int, r: random.Random):
    t0 = datetime(2017, 5, 16, 0, 0, 0)
    for name, k in (("openstack_normal1.log", n // 2), ("openstack_normal2.log", n // 3),
                    ("openstack_abnormal.log", n - n // 2 - n // 3)):
        with open(raw / name, "w") as f:
            for i in sorted(r.randint(0, 10**6) for _ in range(k)):
                src, lvl, comp, t = r.choices(OS_T, [50, 20, 10, 2, 5, 1])[0]
                ts = t0 + timedelta(milliseconds=i * 37)
                ctx = f"[req-{_fill('{uuid}', r)} {_fill('{h32}', r)} {_fill('{h32}', r)} - - -]" if r.random() < .7 else "[-]"
                f.write(f"{src}.log.1.2017-05-16_13:53:08 {ts:%Y-%m-%d %H:%M:%S}.{ts.microsecond // 1000:03d} "
                        f"{r.randint(1000, 30000)} {lvl} {comp} {ctx} {_fill(t, r)}\n")


def write_tickets(path: Path, n: int, r: random.Random):
    import csv
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["subject", "body", "answer", "type", "queue", "priority", "language"])
        for i in range(n):
            q = r.choice(TICKET_Q)
            pr = r.choices(["high", "medium", "low"], [3, 4, 3])[0]
            words = TICKET_WORDS[q].split() + (["urgent", "immediately", "critical"] if pr == "high" else ["whenever", "question"])
            body = " ".join(r.choice(words + "the a my please help with our is not".split()) for _ in range(30))
            w.writerow([f"Issue {r.randint(1, 999)}", body + f" ref {r.randint(10**5, 10**6)}", "ok", "Incident",
                        q, pr, "en" if r.random() < .8 else "de"])


def write_all(raw: Path, seed: int = 0, scale: int = 1):
    raw.mkdir(parents=True, exist_ok=True)
    r = random.Random(seed)
    write_bgl(raw / "BGL.log", 20_000 * scale, r)
    write_hdfs(raw, 2_000 * scale, r)
    write_openstack(raw, 6_000 * scale, r)
    write_tickets(raw / "tickets.csv", 2_000 * scale, r)


if __name__ == "__main__":
    write_all(Path(sys.argv[1] if len(sys.argv) > 1 else "data_synth/raw"))
