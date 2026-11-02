#!/usr/bin/env bash
# PRE_ARM_HOOK of the reboot series (baseline-pair part e): record the post-boot state of this cycle before the arm starts. Read-only. $1 = arm.
echo "arm=$1"
echo "boot_id=$(cat /proc/sys/kernel/random/boot_id)"
echo "boot_time=$(uptime -s)"
echo "uptime_s_at_hook=$(cut -d' ' -f1 /proc/uptime)"
echo "rescue_sshd_2222_listeners=$(ss -ltn | grep -c ':2222 ')"
echo "watchdog0=$(ls /dev/watchdog0 2>&1)"
echo "hung_task_panic=$(sysctl -n kernel.hung_task_panic)"
echo "swap_lines=$(swapon --show --noheadings | wc -l)"
echo "nvme_dmesg_hits=$(sudo -n dmesg 2>/dev/null | grep -i -c -E 'nvme.*(timeout|reset|abort|error)')"
echo "holder_pids=$(pgrep -f kar_holder2 | tr '\n' ' ')"
echo "ready_file_mtime=$(stat -c %y "$HOME/work/gpu-runs/holder2/jobs/READY" 2>&1)"
echo "thp=$(cat /sys/kernel/mm/transparent_hugepage/enabled) defrag=$(cat /sys/kernel/mm/transparent_hugepage/defrag)"
grep -E "MemFree|MemAvailable|^Cached|Shmem:|AnonHugePages" /proc/meminfo | tr -s ' ' | tr '\n' ';'; echo
echo "buddyinfo:"; cat /proc/buddyinfo
