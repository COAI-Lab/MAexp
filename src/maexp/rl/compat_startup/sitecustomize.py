# Enabled only on the RL launcher's child-process PYTHONPATH. No installed file
# is changed; a separate Python process retains its original environment.
from maexp.rl.compat import apply
apply()
