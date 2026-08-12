from __future__ import annotations

import logging
import os


_RUNTIME_CONFIGURED = False


def _seed_from_environment() -> int:
    """Return a stable training seed while allowing an explicit override."""
    value = os.getenv("BONE_AGE_SEED", "42")
    try:
        return int(value)
    except ValueError:
        logging.warning("Ignoring invalid BONE_AGE_SEED=%r; using 42.", value)
        return 42


def configure_tensorflow_runtime() -> None:
    global _RUNTIME_CONFIGURED
    if _RUNTIME_CONFIGURED:
        return

    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
    os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
    os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
    os.environ.setdefault("TF_NUM_INTEROP_THREADS", "2")
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("KMP_BLOCKTIME", "0")

    import tensorflow as tf

    tf.get_logger().setLevel("ERROR")
    logging.getLogger("tensorflow").setLevel(logging.ERROR)
    try:
        tf.config.threading.set_intra_op_parallelism_threads(2)
        tf.config.threading.set_inter_op_parallelism_threads(2)
    except RuntimeError:
        logging.debug("TensorFlow threading config already initialized; skipping thread config.")
    tf.keras.utils.set_random_seed(_seed_from_environment())

    # Let TensorFlow grow GPU memory on demand instead of reserving all of it at
    # startup.  This is a no-op on CPU-only systems and preserves GPU use.
    for device in tf.config.list_physical_devices("GPU"):
        try:
            tf.config.experimental.set_memory_growth(device, True)
        except RuntimeError:
            # A caller may have initialized TensorFlow before this helper; model
            # execution remains valid in that case, only memory growth is skipped.
            logging.debug("TensorFlow GPU already initialized: %s", device.name)

    _RUNTIME_CONFIGURED = True


def report_tensorflow_devices() -> None:
    """Print the devices TensorFlow can use at the start of training."""
    import tensorflow as tf

    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        print("TensorFlow GPU devices detected:")
        for device in gpus:
            print(f"  {device.name}")
    else:
        print("TensorFlow GPU devices detected: none; using CPU.")
