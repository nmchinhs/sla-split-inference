"""gRPC channel/server options shared by the device and the edge."""

DEFAULT_EDGE_PORT = 50051

# gRPC's default 4 MiB receive limit is smaller than some intermediate tensors.
MAX_MESSAGE_BYTES = 64 * 1024 * 1024
# After a lost connection gRPC waits longer and longer before it tries again (up to 2 minutes) and
# looks a host name up at most every 30 s. Capped, so that a device finds a restarted edge soon.
RECONNECT_MAX_MS = 1000
RECONNECT_MIN_MS = 200

GRPC_OPTIONS = [
    ("grpc.max_send_message_length", MAX_MESSAGE_BYTES),
    ("grpc.max_receive_message_length", MAX_MESSAGE_BYTES),
    ("grpc.initial_reconnect_backoff_ms", RECONNECT_MIN_MS),
    ("grpc.min_reconnect_backoff_ms", RECONNECT_MAX_MS),
    ("grpc.max_reconnect_backoff_ms", RECONNECT_MAX_MS),
    ("grpc.dns_min_time_between_resolutions_ms", RECONNECT_MAX_MS),
]
