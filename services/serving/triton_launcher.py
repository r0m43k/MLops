"""Apply two narrow fixes to the pinned upstream 1.3.2 image helper.

Its embedded 1.3.4 helper forwards argparse names as --t_log_verbose and
--t_exit_on_error; Triton accepts --log-verbose and --exit-on-error.
The official upstream main branch fixes the flag conversion, but changing
the image would also change the inference runtime. Fail closed if the
expected old source changes. All model synchronization remains upstream.
"""
import os
from pathlib import Path
import runpy
import shlex
import sys

source = Path("/root/clearml/clearml_serving/engines/triton/triton_helper.py")
text = source.read_text()
fixes = {
    "cmd.append('--{}={}'.format(k, v))":
        "cmd.append('--{}={}'.format(k[2:].replace('_', '-'), str(v).lower()))",
    "'--repository-poll-secs={}'.format(update_frequency_sec)":
        "'--repository-poll-secs={}'.format(max(1, int(update_frequency_sec)))",
}
for old, new in fixes.items():
    if text.count(old) != 1:
        raise RuntimeError("Pinned Triton helper differs from reviewed source; review launcher patch")
    text = text.replace(old, new)
target = Path("/tmp/mlops_triton_helper.py")
target.write_text(text)
sys.path.insert(0, "/root/clearml")
sys.argv = [str(target)] + shlex.split(os.environ.get("CLEARML_TRITON_HELPER_ARGS", ""))
print("Applied reviewed Triton helper fixes: CLI argument names and integer poll interval", flush=True)
runpy.run_path(str(target), run_name="__main__")
