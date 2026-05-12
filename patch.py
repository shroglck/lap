import re

with open("src/lap/training/config.py", "r") as f:
    content = f.read()

new_config = """    TrainConfig(
        name="fast_replicated",
        model=lap_config.LAPConfig(
            action_dim=7,
            action_horizon=16,
            max_token_len=220,
            use_fast=True,
            enable_action_training=False,
            enable_langact_training=True,
        ),
        batch_size=2048,
    ),
"""

# Insert right after pi0_replicated
target = """    TrainConfig(
        name="pi0_replicated",
        model=lap_config.LAPConfig(
            action_dim=7,
            action_horizon=16,
            max_token_len=220,
            enable_action_training=True,
            enable_langact_training=False,
        ),
        batch_size=2048,
    ),"""

content = content.replace(target, target + "\n" + new_config)

with open("src/lap/training/config.py", "w") as f:
    f.write(content)
