"""PU seed-42 training protocol used by the main experiment entry point.

The three public-SGD values are passed to the native optimizer. The remaining
values describe the original fixed experiment protocol and are checked before
execution; see train.py for the corresponding native reference checks.
"""
SEED = 42
SCENARIOS = {"pu_standard_cil5": 5, "pu_industrial4": 4}
CLIENTS = 4
WINDOW_LENGTH = 4096
MEMORY_PER_CLIENT = 192
COMMUNICATION_ROUNDS_PER_STAGE = 50
LOCAL_EPOCHS_PER_ROUND = 5
PRIVATE_EPOCHS_PER_STAGE = 5
BATCH_SIZE = 64
EVAL_BATCH_SIZE = 256
LEARNING_RATE = 0.01
MOMENTUM = 0.9
WEIGHT_DECAY = 0.0001
ALPHA = 5.0
TEMPERATURE_OLD = 5.0
TEMPERATURE_NEW = 3.0
