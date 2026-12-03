"""Generated math set (PLAN §10): procedurally generated multi-step word problems
(2–5 steps) whose answers are computed in Python, with a fixed seed.

Each problem follows one person through a short story. Every step changes a running
quantity with one arithmetic operation (add, subtract, multiply, divide evenly, or a
price/rate step), and the numbers are chosen so every intermediate value is a positive
whole number. Three story families:
- counting: a collection of items that grows and shrinks;
- money: buying items at a price, getting a discount, paying with bills, change;
- travel: driving legs at given speeds and times, then a return or extra leg.
The answer is the final value (a whole number). The data is not stored in git; its
SHA-1 is recorded so the exact set can be checked and regenerated.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np

NAMES = ["Ava", "Ben", "Chloe", "Diego", "Emma", "Farid", "Grace", "Hiro", "Isla", "Jamal",
         "Keiko", "Liam", "Maya", "Nikhil", "Olivia", "Pablo", "Quinn", "Rosa", "Sam", "Tara"]
ITEMS = ["marbles", "stickers", "baseball cards", "seashells", "stamps", "coins", "beads",
         "postcards", "pencils", "comic books"]
GOODS = [("notebook", "notebooks"), ("sandwich", "sandwiches"), ("ticket", "tickets"),
         ("plant", "plants"), ("candle", "candles"), ("puzzle", "puzzles")]


def _pl(k: int, word: str, plural: str | None = None) -> str:
    """'1 hour' / '3 hours'."""
    return f"{k} {word if k == 1 else (plural or word + 's')}"


EXTRAS = ["pays ${} for delivery", "pays a ${} service fee", "buys a ${} gift card",
          "pays ${} for gift wrapping"]


def _counting(rng, n_steps, name):
    item = ITEMS[rng.integers(len(ITEMS))]
    x = int(rng.integers(12, 60))
    sents = [f"{name} has {x} {item}."]
    for _ in range(n_steps - 1):
        op = rng.choice(["add", "sub", "mul", "div"])
        if op == "add":
            k = int(rng.integers(5, 40))
            x += k
            sents.append(f"Then {name} gets {k} more {item} from a friend.")
        elif op == "sub" and x > 6:
            k = int(rng.integers(1, x // 2 + 1))
            x -= k
            sents.append(f"{name} gives away {k} of the {item}.")
        elif op == "mul" and x < 200:
            k = int(rng.choice([2, 3]))
            x *= k
            sents.append(f"{name}'s collection {'doubles' if k == 2 else 'triples'} after a trade.")
        else:
            divs = [d for d in (2, 3, 4, 5) if x % d == 0]
            if divs:
                d = int(rng.choice(divs))
                x //= d
                sents.append(f"{name} splits the {item} equally into {d} boxes and keeps one box.")
            else:
                k = int(rng.integers(3, 20))
                x += k
                sents.append(f"{name} finds {k} more {item}.")
    return " ".join(sents) + f" How many {item} does {name} have now?", x


def _money(rng, n_steps, name):
    one, many = GOODS[rng.integers(len(GOODS))]
    price = int(rng.integers(2, 16))
    q = int(rng.integers(2, 9))
    total = price * q
    sents = [f"A {one} costs ${price}. {name} buys {q} {many}."]
    steps = 1
    while steps < n_steps:
        op = rng.choice(["more", "discount", "extra"])
        if op == "more":
            k = int(rng.integers(1, 6))
            total += k * price
            sents.append(f"Later, {name} buys {k} more {one if k == 1 else many} at the same price.")
        elif op == "discount" and total >= 10:
            d = int(rng.integers(1, total // 4 + 1))
            total -= d
            sents.append(f"At checkout, {name} gets a ${d} discount.")
        else:
            e = int(rng.integers(3, 25))
            total += e
            sents.append(f"{name} also " + EXTRAS[rng.integers(len(EXTRAS))].format(e) + ".")
        steps += 1
    if rng.random() < 0.5:
        bill = int(((total // 50) + 1) * 50)
        return (" ".join(sents) + f" {name} pays with ${bill}. How many dollars of change does "
                f"{name} get?", bill - total)
    return " ".join(sents) + f" How many dollars does {name} spend in total?", total


def _travel(rng, n_steps, name):
    v = int(rng.integers(3, 13)) * 5
    t = int(rng.integers(1, 5))
    d = v * t
    sents = [f"{name} drives at {v} miles per hour for {_pl(t, 'hour')}."]
    for _ in range(n_steps - 1):
        op = rng.choice(["leg", "back", "twice"])
        if op == "leg":
            v2, t2 = int(rng.integers(3, 13)) * 5, int(rng.integers(1, 4))
            d += v2 * t2
            sents.append(f"Then {name} drives for {_pl(t2, 'more hour', 'more hours')} at "
                         f"{v2} miles per hour.")
        elif op == "back" and d > 20:
            b = int(rng.integers(5, d // 2 + 1))
            d -= b
            sents.append(f"{name} realizes a turn was missed and drives {_pl(b, 'mile')} back.")
        else:
            k = int(rng.integers(10, 60))
            d += k
            sents.append(f"A detour adds {k} miles to the trip.")
    return " ".join(sents) + f" How many miles from the start is {name} now?", d


FAMILIES = [_counting, _money, _travel]


def generate(n: int = 500, seed: int = 0) -> list[dict]:
    rng = np.random.default_rng(seed)
    out, seen = [], set()
    while len(out) < n:
        fam = int(rng.integers(len(FAMILIES)))
        steps = int(rng.integers(2, 6))  # 2..5
        q, a = FAMILIES[fam](rng, steps, NAMES[rng.integers(len(NAMES))])
        if q in seen or a <= 0:
            continue
        seen.add(q)
        out.append({"id": f"genmath:{len(out)}", "question": q, "answer": str(a),
                    "family": FAMILIES[fam].__name__.strip("_"), "steps": steps})
    return out


def data_hash(items: list[dict]) -> str:
    return hashlib.sha1(json.dumps(items, sort_keys=True).encode()).hexdigest()
