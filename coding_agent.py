"""Direct Crossplay baseline using public zero-based slot and lamp labels."""

from itertools import permutations


def planner(task, x, length):
    """Repeat the blocked slot or target lamp in every symbol."""
    return [x] * length


def executor(task, y, message):
    """Read a repeated label, also accepting a single zero-padded label."""
    nonzero = [digit for digit in message if digit]
    label = nonzero[0] if len(nonzero) == 1 else message[0]
    if task == "circuit":
        return y.index(label)
    if task == "schedule":
        if label == y:
            # Inconsistent labels leave two slots tied under the uniform prior.
            return (y + 1) % 3
        return 3 - y - label
    raise ValueError(task)


def _check(task, length):
    labels = range(3)
    observations = labels if task == "schedule" else tuple(permutations(labels))
    correct = total = 0
    for x in labels:
        message = planner(task, x, length)
        assert len(message) == length and all(d in labels for d in message)
        for y in observations:
            if task == "schedule" and x == y:
                continue
            action = executor(task, y, message)
            assert action in labels
            if task == "schedule":
                correct += action not in (x, y)
            else:
                correct += y[action] == x
            total += 1
    print(f"{task} L={length} {correct}/{total}")
    assert correct == total == (6 if task == "schedule" else 18)


if __name__ == "__main__":
    for task in ("schedule", "circuit"):
        for length in (1, 4):
            _check(task, length)
