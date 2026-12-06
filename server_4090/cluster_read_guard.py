"""Read-only Slurm admission checks. Never allocate just to check availability."""
import shlex
import subprocess
import os
from pathlib import Path


def admit_read(target, prefix):
    host=target['submit_host'];node=target['node']
    def query(args):
        env=os.environ.copy()
        env['HOME']=env.get('HOME') or str(Path.home())
        env['PATH']=env.get('PATH') or os.defpath
        # The Dashboard runs in OpenPI's Conda environment. Its OpenSSL can
        # shadow the system libcrypto used by OpenSSH on login-server.
        for key in ('LD_LIBRARY_PATH','LD_PRELOAD','OPENSSL_CONF','OPENSSL_MODULES'):
            env.pop(key,None)
        result=subprocess.run(['ssh','-T','-o','BatchMode=yes','-o','ConnectTimeout=8',host,shlex.join(args)],capture_output=True,text=True,timeout=15,env=env)
        if result.returncode:
            detail=(result.stderr or result.stdout).strip().splitlines()
            reason=detail[-1] if detail else f'exit {result.returncode}'
            raise RuntimeError(f'无法核对 {host} 上的 Slurm 状态（{args[0]}）：{reason}；未提交远端索引任务')
        return result.stdout
    states=query(['sinfo','-h','-N','-n',node,'-o','%T']).split()
    if not states or any(state.lower().removesuffix('-') not in {'idle','mixed','allocated'} for state in states):
        raise RuntimeError(f'{node} 当前不可调度（{" / ".join(states) or "unknown"}）；保留固定索引，未提交作业')
    rows=query(['squeue','--me','-h','-o','%j|%T|%n']).splitlines()
    for row in rows:
        fields=row.split('|')
        if len(fields)==3 and fields[0].startswith(prefix) and node in fields[2].split(','):
            raise RuntimeError(f'{node} 已有同类索引作业 {fields[0]}（{fields[1]}）；不重复提交')
