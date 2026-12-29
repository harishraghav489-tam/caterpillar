"""Pure maths: turn limiting and gravity removal."""
import math

G = 9.81


def limit_turn(v, w, min_radius):
    """While driving, keep the turn wide enough that no wheel runs backwards."""
    if v and min_radius > 0:
        limit = abs(v) / min_radius
        w = max(-limit, min(limit, w))
    return v, w


def gravity_free(acc, quat):
    """Accelerometer minus gravity, both in the sensor frame. quat = (w,x,y,z)."""
    w, x, y, z = quat
    n = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    g = (2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y))
    return [a - G * k for a, k in zip(acc, g)]


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))
