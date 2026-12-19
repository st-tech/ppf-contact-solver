#!/bin/bash
# File: .github/workflows/scripts/instance-diagnostics.sh
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: Apache v2.0
#
# Print what the GPU build instance was doing, for a step that hung or died.
#
#   ssh ... ubuntu@localhost 'bash -s' < instance-diagnostics.sh
#
# WHY. Run 50275921916 lost its runner 51 minutes into `fast_check` (19 minutes
# when it passes). GitHub kept no log for the job, so nothing said whether the
# container, the GPU, the tunnel or the disk was at fault. The instance is
# where the evidence is, and it is terminated at the end of the job, so this
# reads it first. Every command is best effort: one that fails must not hide
# the next.

section() { printf '\n===== %s =====\n' "$1"; }

section "time and load"
date -u
uptime
section "memory and disk"
free -m
df -h / /var/lib/docker 2>/dev/null
section "containers (all, with age)"
sudo -n docker ps -a --format 'table {{.ID}}\t{{.Names}}\t{{.Status}}\t{{.Image}}' 2>&1 | head -20
for name in $(sudo -n docker ps -q 2>/dev/null); do
  section "container $name: processes"
  sudo -n docker top "$name" 2>&1 | head -40
  section "container $name: last 200 log lines"
  sudo -n docker logs --tail 200 "$name" 2>&1
  section "container $name: stats"
  sudo -n docker stats --no-stream "$name" 2>&1
done
section "files the step wrote"
ls -la /tmp/*.log 2>&1
for f in /tmp/fast_check.log /tmp/headless.log; do
  [ -f "$f" ] && { section "tail of $f"; tail -n 200 "$f"; }
done
section "GPU"
nvidia-smi 2>&1 | head -30
nvidia-smi --query-gpu=utilization.gpu,memory.used,temperature.gpu --format=csv 2>&1
section "busiest processes"
ps -eo pid,etimes,pcpu,pmem,stat,args --sort=-pcpu 2>&1 | head -15
section "kernel messages (OOM, GPU Xid, I/O)"
sudo -n dmesg -T 2>&1 | grep -iE 'oom|out of memory|killed process|xid|nvrm|i/o error|hung task|blocked for more than' | tail -30
section "docker daemon, last 40 lines"
sudo -n journalctl -u docker --no-pager -n 40 2>&1
section "sshd, last 20 lines"
sudo -n journalctl -u ssh --no-pager -n 20 2>&1
exit 0
