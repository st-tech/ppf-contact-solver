#!/usr/bin/env python3
# File: .github/workflows/scripts/aws/capacity.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: Apache v2.0
"""EC2 capacity for a CI run: reserved at its start, released at its end.

A workflow that launches EC2 instances lists them once, as its PLAN (the
`plan` input of its `capacity` job, see capacity.yml). At the start of the run
every instance of the plan gets an On-Demand Capacity Reservation; if any one
is refused, the run stops there, minutes in, instead of an hour later when the
job that needed it finally launched. Each job then launches its instance on
its own reservation and cancels that reservation at once: the running
instance holds the capacity from then on.

    capacity.py plan    --plan TEXT --inputs JSON
    capacity.py reserve --plan TEXT --inputs JSON
    capacity.py reserve --workflows FILE... --inputs JSON
    capacity.py launch  KEY 'SUBNET IDS' -- RUN-INSTANCES ARGS...
    capacity.py sweep   [--all] [--list] [--instances]
    capacity.py watch

PLAN, one instance group per line (`#` starts a comment):

    <key> <type> <linux|windows> <count> [<condition>...] [@<region>]

`<type>` and `<count>` are literals or `$<input>`. Every instance gets a
reservation of its own. A count written as the literal 1 gives one instance
named <key>; any other count gives <key>-0, <key>-1, ... (a matrix shard
picks its own). Every condition must hold for
the group to be planned: `<input>=<a>,<b>` (the input is one of those),
`<input>` (true) or `!<input>` (false). `@<region>` (a literal or `@$<input>`)
books that group in another region than the run's own AWS_REGION, for a type
the run's region does not offer; the job that launches it must run in that
region too, and the region must be among the run's EXTRA_REGIONS, which is
what every cleanup below sweeps. The instance type of every planned
instance comes from here, and the launching job's `if:` reads the plan's
GROUPS, so which instances a run needs is written in this one place.

`plan` prints the plan; `reserve` reserves it. Both print the run's CAPACITY
(key -> group, type, platform, reservation) on stdout. With --workflows,
`reserve` reserves the plans of those workflow files at once, for a workflow
that calls them (full-deploy.yml), and prints CAPACITY per file; each file's
inputs are its workflow_call defaults overridden by --inputs.

`launch` launches the instance KEY with the type of the plan ($CAPACITY), on
its reservation if it has one, trying each subnet of the reservation's zone
(or of every zone without one), and prints the instance id. The reservation
is cancelled whatever happens, launched or not.

`sweep` cancels every reservation still open for this run ($GITHUB_RUN_ID),
or with --all for any run of these workflows, then looks again and fails if
any is left. --list only lists. With --instances (the run's last job only,
never the watcher, whose run still has jobs going) it also terminates every
instance tagged with this run's id and confirms none is left running: a job
cancelled while its run-instances call was in flight never recorded the id
its own cleanup terminates by, and two such instances once ran for weeks. Every reservation also ends by itself
LIFETIME_HOURS after it was made, in case nothing reached the sweep.

`watch` releases early, for a workflow whose instances launch long after it
starts (the later stages of full-deploy.yml, the arm64 verification of
release.yml). No job of these workflows may fail without failing the run, so
the first failed job means nothing still reserved can serve a passing run:
it polls the run's jobs and, on the first failure, sweeps. A job that still
launches afterwards launches without a reservation. It ends as soon as no
reservation of the run is open (all launched, or swept).

A RUN'S REGIONS are AWS_REGION plus EXTRA_REGIONS (space separated, may be
empty): reserve, sweep and watch cover all of them, so a reservation or an
instance in a second region is released like one in the first.

Needs AWS credentials and AWS_REGION (not for `plan`); GITHUB_RUN_ID to
reserve, sweep and watch; GH_TOKEN, GITHUB_REPOSITORY and GITHUB_RUN_ATTEMPT
to watch.
"""

import argparse
import datetime
import json
import os
import signal
import subprocess
import sys
import time

# The OIDC session every job takes lasts six hours, so nothing in a run can
# use a reservation after that; it is the backstop if every cleanup missed.
LIFETIME_HOURS = 6
PLATFORMS = {"linux": "Linux/UNIX", "windows": "Windows"}
# How often `watch` looks at the run's jobs.
WATCH_SECONDS = 30
# A zone that is out of the type, or does not offer it at all: try another.
NO_CAPACITY = ("InsufficientInstanceCapacity", "InsufficientCapacity", "Unsupported")
OPEN_STATES = ("active", "pending")
VPC_NAME = "github-actions-vpc"


def log(msg):
    print(msg, file=sys.stderr, flush=True)


def fail(msg):
    log(f"ERROR: {msg}")
    sys.exit(1)


class AwsError(Exception):
    pass


# The calls that ask for capacity. The CLI retries an InsufficientInstanceCapacity
# answer by itself ("reached max retries: 2"), which only delays a refusal that
# is final: these are made once per zone or subnet, and a refusal moves on.
ASKS_FOR_CAPACITY = ("create-capacity-reservation", "run-instances")


# The region every aws() call is made in: AWS_REGION, or the region a loop
# over the run's regions is in (in_region).
_region = []


def current_region():
    return _region[-1] if _region else os.environ["AWS_REGION"]


class in_region:
    def __init__(self, region):
        self.region = region

    def __enter__(self):
        _region.append(self.region)

    def __exit__(self, *exc):
        _region.pop()


def run_regions():
    """AWS_REGION, then each of EXTRA_REGIONS not already named."""
    regions = [os.environ["AWS_REGION"]]
    for r in os.environ.get("EXTRA_REGIONS", "").split():
        if r not in regions:
            regions.append(r)
    return regions


def aws(*args):
    """Run `aws ec2 ...` in the current region and return its parsed JSON output."""
    cmd = ["aws", "ec2", *args, "--region", current_region(), "--output", "json"]
    env = dict(os.environ)
    if args[0] in ASKS_FOR_CAPACITY:
        env["AWS_MAX_ATTEMPTS"] = "1"
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if proc.returncode != 0:
        raise AwsError(proc.stderr.strip() or f"aws exited {proc.returncode}")
    return json.loads(proc.stdout) if proc.stdout.strip() else {}


def is_capacity_refusal(err):
    return any(code in str(err) for code in NO_CAPACITY)


# ---------------------------------------------------------------- the plan


def truthy(value):
    return value is True or str(value).lower() == "true"


def resolve(token, inputs, line):
    if not token.startswith("$"):
        return token
    name = token[1:]
    if name not in inputs:
        fail(f"plan line '{line}' names ${name}, which is not an input")
    return str(inputs[name]).lower() if isinstance(inputs[name], bool) else str(inputs[name])


def holds(cond, inputs, line):
    if "=" in cond:
        name, allowed = cond.split("=", 1)
        return resolve("$" + name, inputs, line) in allowed.split(",")
    if cond.startswith("!"):
        return not truthy(inputs.get(cond[1:], False))
    return truthy(inputs.get(cond, False))


def evaluate(plan_text, inputs):
    """The planned instances, as {key: {group, type, platform}}."""
    capacity = {}
    for raw in plan_text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        fields = line.split()
        if len(fields) < 4:
            fail(f"plan line '{line}' needs <key> <type> <platform> <count>")
        group, type_, platform, count = fields[:4]
        if platform not in PLATFORMS:
            fail(f"plan line '{line}': platform must be one of {', '.join(PLATFORMS)}")
        regions = [t[1:] for t in fields[4:] if t.startswith("@")]
        conditions = [t for t in fields[4:] if not t.startswith("@")]
        if len(regions) > 1:
            fail(f"plan line '{line}' names more than one region")
        if not all(holds(c, inputs, line) for c in conditions):
            continue
        region = resolve(regions[0], inputs, line) if regions else ""
        type_ = resolve(type_, inputs, line)
        n = resolve(count, inputs, line)
        if not n.isdigit():
            fail(f"plan line '{line}': count '{n}' is not a number")
        keys = [group] if count == "1" else [f"{group}-{i}" for i in range(int(n))]
        for key in keys:
            if key in capacity:
                fail(f"plan names {key} twice")
            capacity[key] = {"group": group, "type": type_, "platform": platform}
            if region:
                capacity[key]["region"] = region
    return capacity


def workflow_plan(path, overrides):
    """A workflow file's plan and its inputs: workflow_call defaults + overrides."""
    import yaml  # only this needs it; capacity.yml installs it if missing

    with open(path) as f:
        wf = yaml.safe_load(f)
    plan = (((wf.get("jobs") or {}).get("capacity") or {}).get("with") or {}).get("plan")
    if not isinstance(plan, str):
        fail(f"{path} has no jobs.capacity.with.plan")
    # YAML 1.1 reads the key `on` as true.
    trigger = wf.get("on", wf.get(True)) or {}
    declared = (trigger.get("workflow_call") or {}).get("inputs") or {}
    inputs = {k: (v or {}).get("default") for k, v in declared.items()}
    inputs.update({k: v for k, v in overrides.items() if k in declared})
    return plan, inputs


# ---------------------------------------------------------- reservations


def run_tags():
    return [
        {"Key": "ManagedBy", "Value": "GitHubActions"},
        {"Key": "RunId", "Value": os.environ["GITHUB_RUN_ID"]},
        {"Key": "Workflow", "Value": os.environ.get("GITHUB_WORKFLOW", "")},
    ]


def vpc_zones():
    vpcs = aws("describe-vpcs", "--filters", f"Name=tag:Name,Values={VPC_NAME}")["Vpcs"]
    if not vpcs:
        fail(f"{VPC_NAME} not found in {current_region()}")
    subnets = aws("describe-subnets", "--filters", f"Name=vpc-id,Values={vpcs[0]['VpcId']}")["Subnets"]
    zones = sorted({s["AvailabilityZone"] for s in subnets})
    if not zones:
        fail(f"{VPC_NAME} has no subnet")
    return zones


def reservation(rid):
    found = aws("describe-capacity-reservations", "--capacity-reservation-ids", rid)
    return found["CapacityReservations"][0]


def reserve_one(key, entry, zones, end):
    tags = run_tags() + [{"Key": "Name", "Value": key}]
    spec = json.dumps([{"ResourceType": "capacity-reservation", "Tags": tags}])
    refusals = []
    for zone in zones:
        try:
            made = aws(
                "create-capacity-reservation",
                "--instance-type", entry["type"],
                "--instance-platform", PLATFORMS[entry["platform"]],
                "--availability-zone", zone,
                "--instance-count", "1",
                "--instance-match-criteria", "targeted",
                "--end-date-type", "limited",
                "--end-date", end,
                "--tag-specifications", spec,
            )
        except AwsError as err:
            if not is_capacity_refusal(err):
                raise
            refusals.append(f"{zone}: {err}")
            continue
        rid = made["CapacityReservation"]["CapacityReservationId"]
        for _ in range(30):
            state = reservation(rid)["State"]
            if state == "active":
                log(f"reserved {key}: {entry['type']} ({entry['platform']}) in {zone}, {rid}")
                return rid
            if state != "pending":
                break
            time.sleep(2)
        cancel(rid)
        refusals.append(f"{zone}: the reservation ended {state}, not active")
    for r in refusals:
        log(f"  {r}")
    region = current_region()
    if refusals and all("Unsupported" in r for r in refusals):
        # Not a shortage that clears with time: the type is not offered in
        # any zone the CI network has in this region. Another region, or
        # another type, is the way past it.
        fail(f"{entry['type']} ({key}) is not offered in any zone of the CI network "
             f"in {region} ({', '.join(zones)}); run in a region that offers it")
    fail(f"no zone in {region} has capacity for {key} ({entry['type']}) right now")


def reserve(capacities):
    """Reserve every instance of every plan, or none: a failure cancels the rest."""
    planned = [(k, e) for cap in capacities for k, e in cap.items()]
    if not planned:
        log("the plan needs no instance; nothing reserved.")
        return
    end = (datetime.datetime.now(datetime.timezone.utc)
           + datetime.timedelta(hours=LIFETIME_HOURS)).strftime("%Y-%m-%dT%H:%M:%SZ")
    covered = run_regions()
    for key, entry in planned:
        entry["region"] = entry.get("region") or os.environ["AWS_REGION"]
        if entry["region"] not in covered:
            # Every cleanup sweeps the run's regions and nothing else, so a
            # reservation anywhere else would outlive them all.
            fail(f"the plan books {key} in {entry['region']}, which this run's cleanup "
                 f"does not sweep (its regions: {' '.join(covered)}); add it to EXTRA_REGIONS")
    try:
        for region in dict.fromkeys(e["region"] for _, e in planned):
            with in_region(region):
                zones = vpc_zones()
                for key, entry in planned:
                    if entry["region"] == region:
                        entry["reservation"] = reserve_one(key, entry, zones, end)
    except BaseException:
        log("cancelling every reservation this run made so far.")
        sweep(only_run=True, list_only=False, strict=False)
        raise
    log(f"{len(planned)} reservation(s) made; each ends by itself at {end} at the latest.")


def cancel(rid):
    """Cancel one reservation; True once it is no longer open."""
    try:
        aws("cancel-capacity-reservation", "--capacity-reservation-id", rid)
    except AwsError as err:
        log(f"cancel {rid}: {err}")
    try:
        state = reservation(rid)["State"]
    except AwsError as err:
        log(f"describe {rid}: {err}")
        return False
    if state in OPEN_STATES:
        return False
    log(f"capacity reservation {rid} is {state}.")
    return True


def open_reservations(only_run):
    tag = (f"Name=tag:RunId,Values={os.environ['GITHUB_RUN_ID']}" if only_run
           else "Name=tag:ManagedBy,Values=GitHubActions")
    found = aws("describe-capacity-reservations", "--filters", tag,
                f"Name=state,Values={','.join(OPEN_STATES)}")
    return found["CapacityReservations"]


def name_of(r):
    return next((t["Value"] for t in r.get("Tags", []) if t["Key"] == "Name"), "?")


def sweep(only_run, list_only, strict=True):
    """Cancel every open reservation in scope, in every region of the run
    (only_run) or in AWS_REGION alone (the kill switch's per-region call)."""
    for region in (run_regions() if only_run else [os.environ["AWS_REGION"]]):
        with in_region(region):
            sweep_region(only_run, list_only, strict)


def sweep_region(only_run, list_only, strict):
    left = open_reservations(only_run)
    for r in left:
        log(f"open in {current_region()}: {r['CapacityReservationId']} {name_of(r)} {r['InstanceType']} "
            f"{r['AvailabilityZone']} used {r['TotalInstanceCount'] - r['AvailableInstanceCount']}"
            f"/{r['TotalInstanceCount']}")
    if list_only:
        return
    for attempt in range(3):
        for r in left:
            cancel(r["CapacityReservationId"])
        # The double check: whatever the cancels said, ask AWS again.
        left = open_reservations(only_run)
        if not left:
            log(f"no capacity reservation is left open in {current_region()}.")
            return
        time.sleep(5)
    ids = " ".join(r["CapacityReservationId"] for r in left)
    if strict:
        fail(f"these reservations are still open after three tries: {ids}")
    log(f"WARNING: still open: {ids}")


# ------------------------------------------------------------------ watch


def failed_jobs():
    """Names of this run attempt's jobs that failed; None if GitHub did not answer."""
    path = (f"repos/{os.environ['GITHUB_REPOSITORY']}/actions/runs/{os.environ['GITHUB_RUN_ID']}"
            f"/attempts/{os.environ.get('GITHUB_RUN_ATTEMPT', '1')}/jobs?per_page=100")
    out = subprocess.run(
        ["gh", "api", "--paginate", path, "--jq",
         '.jobs[] | select(.conclusion == "failure" or .conclusion == "timed_out") | .name'],
        capture_output=True, text=True)
    if out.returncode != 0:
        log(f"listing the run's jobs failed, trying again: {out.stderr.strip()}")
        return None
    return [line for line in out.stdout.splitlines() if line]


def watch():
    reported = None
    while True:
        left = []
        for region in run_regions():
            with in_region(region):
                left += open_reservations(only_run=True)
        if not left:
            log("no reservation of this run is open any more; nothing to watch.")
            return
        names = sorted(name_of(r) for r in left)
        if names != reported:
            log(f"{len(left)} reservation(s) open: {', '.join(names)}")
            reported = names
        failed = failed_jobs()
        if failed:
            log(f"failed: {'; '.join(failed)}. The run cannot pass, so none of the "
                "open reservations is needed; releasing them now.")
            sweep(only_run=True, list_only=False)
            return
        time.sleep(WATCH_SECONDS)


LIVE_INSTANCE_STATES = "pending,running,stopping,stopped"


def live_run_instances():
    found = aws("describe-instances", "--filters",
                f"Name=tag:RunId,Values={os.environ['GITHUB_RUN_ID']}",
                "Name=tag:ManagedBy,Values=GitHubActions",
                f"Name=instance-state-name,Values={LIVE_INSTANCE_STATES}")
    # Never a persistent dev host (provision-dev-host.yml,
    # Purpose=PersistentDevHost), whatever else it is tagged.
    return [i for r in found["Reservations"] for i in r["Instances"]
            if not any(t["Key"] == "Purpose" and t["Value"] == "PersistentDevHost"
                       for t in i.get("Tags", []))]


def terminate_run_instances():
    """Terminate every instance of this run still alive, in each of its regions."""
    for region in run_regions():
        with in_region(region):
            terminate_region_instances()


def terminate_region_instances():
    for attempt in range(3):
        live = live_run_instances()
        if not live:
            log(f"no instance of this run is left running in {current_region()}.")
            return
        ids = [i["InstanceId"] for i in live]
        for i in live:
            log(f"terminating {i['InstanceId']} {i['InstanceType']} ({i['State']['Name']}), "
                f"launched {i['LaunchTime']}")
        try:
            aws("terminate-instances", "--instance-ids", *ids)
        except AwsError as err:
            log(f"terminate-instances: {err}")
        time.sleep(5)
    left = " ".join(i["InstanceId"] for i in live_run_instances())
    if left:
        fail(f"these instances of the run are still running after three tries: {left}")
    log(f"no instance of this run is left running in {current_region()}.")


# ----------------------------------------------------------------- launch


def launch(key, subnets, run_args):
    capacity = json.loads(os.environ.get("CAPACITY") or "{}")
    if key not in capacity:
        fail(f"the run's plan has no instance '{key}' (CAPACITY has: {', '.join(capacity) or 'none'})")
    entry = capacity[key]
    if entry.get("region", os.environ["AWS_REGION"]) != os.environ["AWS_REGION"]:
        fail(f"{key} was reserved in {entry['region']}, but this job runs in "
             f"{os.environ['AWS_REGION']}: set its AWS_REGION to the plan's @region")
    rid = entry.get("reservation", "")
    target = []
    try:
        if rid:
            r = reservation(rid)
            if r["State"] == "active":
                zone = r["AvailabilityZone"]
                subnets = [s["SubnetId"] for s in aws(
                    "describe-subnets", "--subnet-ids", *subnets,
                    "--filters", f"Name=availability-zone,Values={zone}")["Subnets"]]
                target = ["--capacity-reservation-specification",
                          f"CapacityReservationTarget={{CapacityReservationId={rid}}}"]
                log(f"launching {key} ({entry['type']}) on its reservation in {zone}")
            else:
                # Cancelled by an earlier attempt's cleanup, or past its end:
                # a re-run of a failed job launches as if nothing was reserved.
                log(f"::warning::the reservation of {key} is {r['State']}; launching without it")
        refusals = []
        for subnet in subnets:
            try:
                out = aws("run-instances", *run_args, "--instance-type", entry["type"],
                          "--subnet-id", subnet, *target)
            except AwsError as err:
                if not is_capacity_refusal(err):
                    fail(f"run-instances failed for a reason other than capacity: {err}")
                refusals.append(str(err))
                log(f"no {entry['type']} capacity in one subnet; trying the next.")
                continue
            instance = out["Instances"][0]["InstanceId"]
            log(f"launched {key}: {instance}")
            print(instance)
            return
        for r in refusals:
            log(f"  {r}")
        fail(f"no subnet had {entry['type']} capacity for {key}")
    finally:
        if rid and not cancel(rid):
            log(f"::warning::the reservation of {key} ({rid}) is still open; the run's sweep cancels it")


# ------------------------------------------------------------------- main


def on_signal(signum, _frame):
    raise KeyboardInterrupt(f"signal {signum}")


def main():
    signal.signal(signal.SIGTERM, on_signal)
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "reserve"):
        p = sub.add_parser(name)
        p.add_argument("--plan", default="")
        p.add_argument("--workflows", nargs="*", default=[])
        p.add_argument("--inputs", default="{}")
    p = sub.add_parser("launch")
    p.add_argument("key")
    p.add_argument("subnets")
    p.add_argument("run_args", nargs=argparse.REMAINDER)
    p = sub.add_parser("sweep")
    p.add_argument("--all", action="store_true")
    p.add_argument("--list", action="store_true")
    p.add_argument("--instances", action="store_true")
    sub.add_parser("watch")
    args = parser.parse_args()

    if args.command in ("plan", "reserve"):
        inputs = json.loads(args.inputs or "{}")
        if args.workflows:
            if args.plan:
                fail("give --plan or --workflows, not both")
            plans = {f: evaluate(*workflow_plan(f, inputs)) for f in args.workflows}
            if args.command == "reserve":
                reserve(list(plans.values()))
            result = {os.path.basename(f): cap for f, cap in plans.items()}
        else:
            result = evaluate(args.plan, inputs)
            if args.command == "reserve":
                reserve([result])
        print(json.dumps(result, separators=(",", ":")))
    elif args.command == "launch":
        run_args = args.run_args[1:] if args.run_args[:1] == ["--"] else args.run_args
        launch(args.key, args.subnets.split(), run_args)
    elif args.command == "watch":
        watch()
    else:
        if args.instances and (args.all or args.list):
            fail("--instances terminates this run's instances; it takes neither --all nor --list")
        try:
            sweep(only_run=not args.all, list_only=args.list)
        finally:
            # Even if a reservation would not cancel: the instances cost more.
            if args.instances:
                terminate_run_instances()


if __name__ == "__main__":
    try:
        main()
    except AwsError as err:
        fail(str(err))
    except KeyboardInterrupt as why:
        fail(f"interrupted ({why}); whatever this step reserved was cancelled above")
