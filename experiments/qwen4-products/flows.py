"""Black-box product checks. Only user-facing controls are used to change app data."""

import re
from decimal import Decimal

SAMPLES = {
    "bench": [
        ("BF16 원본", 1257, "9.5", False),
        ("무손실 GB10", 1412, "6.25", True),
        ("비트 검증", 512, "4", True),
    ],
    "trip": [
        ("공항 열차", "C", 10001),
        ("점심 식사", "A", 701),
        ("전시 관람", "B", 8201),
    ],
    "stock": [
        ("유리잔", 2, 8, 3200),
        ("드립 필터", 16, 12, 900),
        ("원두 봉투", 0, 5, 7100),
    ],
}
FIELDS = {
    "bench": ("name", "tokens", "seconds", "exact", "only"),
    "trip": ("name", "payer", "amount"),
    "stock": ("name", "stock", "target", "unit", "only"),
}
EXTRA = {"bench": ("base",), "trip": ("incA", "incB", "incC"), "stock": ("pack",)}


class Observation(Exception):
    pass


def need(condition, code):
    if not condition:
        raise Observation(code)


def num(locator, expected, places=False):
    need(locator.count() == 1 and locator.is_visible(), "number-missing")
    val = locator.inner_text().strip().replace("−", "-")
    match = r"[+-]?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)"
    if places:
        match += r"\.[0-9]{2}"
    need(re.fullmatch(match, val), "number-format")
    need(Decimal(val.replace(",", "")) == Decimal(str(expected)), "wrong-number")


def rows(page):
    return page.locator("#rows > *")


def find(page, name):
    r = rows(page).filter(has_text=name)
    need(r.count() == 1 and r.is_visible(), "missing-row")
    return r


def expect_names(page, names):
    visible = rows(page).all_inner_texts()
    need(
        len(visible) == len(names)
        and all(sum(name in t for t in visible) == 1 for name in names),
        "row-list",
    )


def select(page, sel, value):
    page.locator("#" + sel).select_option(value=value)


def setcheck(page, sel, value):
    box = page.locator("#" + sel)
    if box.is_checked() != value:
        # A styled checkbox may have a large visible label over its native input.
        label = page.locator(f'label[for="{sel}"]:visible')
        if label.count() == 1:
            label.click()
        else:
            box.set_checked(value)
    need(box.is_checked() == value, "checkbox")


def fill(page, case, item):
    for key, value in zip(FIELDS[case], item, strict=False):
        if key == "payer":
            select(page, key, value)
        elif key == "exact":
            setcheck(page, key, value)
        else:
            page.locator("#" + key).fill(str(value))


def add(page, case, item, *, pack=None, people=None):
    fill(page, case, item)
    if pack is not None:
        page.locator("#pack").fill(str(pack))
    if people is not None:
        for who in "ABC":
            setcheck(page, "inc" + who, who in people)
    page.locator("button#add").click()


def seed(page, case):
    for item in SAMPLES[case]:
        add(page, case, item)
    expect_names(page, [v[0] for v in SAMPLES[case]])


def erase(page, name):
    find(page, name).locator("button.remove").click()


def sums(page, case, data):
    if case == "bench":
        num(page.locator("#count"), len(data))
        value = sum(v[1] for v in data) / sum(float(v[2]) for v in data) if data else 0
        num(page.locator("#rate"), f"{value:.2f}", places=bool(data))
        for name, n, s, _ in data:
            num(find(page, name).locator(".rate"), f"{n / float(s):.2f}", places=True)
    elif case == "stock":
        num(page.locator("#count"), len(data))
        total = 0
        for name, stock, target, price in data:
            count = max(0, target - stock)
            total += count * price
            num(find(page, name).locator(".need"), count)
            num(find(page, name).locator(".cost"), count * price)
        num(page.locator("#total"), total)
    else:
        people = [(*r, "ABC") for r in data]
        balances(page, people)


def balances(page, data):
    expected = dict.fromkeys("ABC", 0)
    for name, payer, amount, group in data:
        expected[payer] += amount
        each, extra = divmod(amount, len(group))
        for i, k in enumerate(group):
            expected[k] -= each + int(i < extra)
        content = find(page, name).inner_text().replace(",", "")
        need(
            str(amount) in content
            and {"A": "지우", "B": "민수", "C": "수아"}[payer] in content,
            "payer-or-amount",
        )
    need(sum(expected.values()) == 0, "nonzero-book")
    num(page.locator("#sum"), sum(r[2] for r in data))
    for k, v in expected.items():
        num(page.locator("#net" + k), v)


def invalid(page, case, values, names=(), **kw):
    add(page, case, values, **kw)
    expect_names(page, names)
    error = page.locator("#error")
    need(
        error.count() == 1 and error.is_visible() and error.inner_text().strip(),
        "error-not-visible",
    )


def check(page, case, turn, key):
    data = SAMPLES[case]
    names = [item[0] for item in data]
    fields = FIELDS[case] + (EXTRA[case] if turn > 1 else ())
    loc = page.locator
    if key == "empty":
        need(
            loc("#rows").count() == 1 and loc("button#add").is_visible(),
            "missing-controls",
        )
        for f in fields:
            if f == "base":
                continue
            typ = (
                "select"
                if f in ("payer", "base")
                else (
                    "input[type=checkbox]"
                    if f in ("exact", "only", "incA", "incB", "incC")
                    else ("input" if f == "name" else "input[type=number]")
                )
            )
            need(loc(f"{typ}#{f}").count() == 1, "missing-input-" + f)
        if case != "trip":
            need(not loc("#only").is_checked(), "unexpected-filter")
            num(loc("#count"), 0)
        if case == "trip":
            num(loc("#sum"), 0)
        if case == "stock":
            num(loc("#total"), 0)
        expect_names(page, [])
    elif key == "add":
        seed(page, case)
        sums(page, case, data)
    elif key == "math":
        series = {
            "bench": [
                ("기준선", 1, "3", True),
                ("실험", 777, "2.125", False),
                ("초기", 895, "12", True),
            ],
            "trip": [("바다", "B", 1), ("박물관", "B", 4), ("도서관", "C", 2)],
            "stock": [
                ("첫 품목", 6, 6, 217),
                ("두 번째", 0, 321, 1520),
                ("세 번째", 9, 1, 110),
            ],
        }[case]
        for item in series:
            add(page, case, item)
        sums(page, case, series)
    elif key == "view":
        if case == "trip":
            for item in [
                ("답사비", "B", 121),
                ("샌드위치", "B", 125),
                ("입장권", "B", 100),
            ]:
                add(page, case, item)
            balances(
                page,
                [
                    ("답사비", "B", 121, "ABC"),
                    ("샌드위치", "B", 125, "ABC"),
                    ("입장권", "B", 100, "ABC"),
                ],
            )
        else:
            seed(page, case)
            active = data[1:] if case == "bench" else data[::2]
            setcheck(page, "only", True)
            expect_names(page, [r[0] for r in active])
            sums(page, case, active)
            setcheck(page, "only", False)
            expect_names(page, names)
            sums(page, case, data)
    elif key in ("delete", "persist"):
        seed(page, case)
        if key == "persist":
            page.reload(wait_until="load")
            expect_names(page, names)
            sums(page, case, data)
        erase(page, names[1])
        if key == "persist":
            page.reload(wait_until="load")
        expect_names(page, names[::2])
        sums(page, case, data[::2])
    elif key == "invalid":
        invalid(page, case, ("   ", *data[0][1:]))
        field = 2 if case == "trip" else 1
        for wrong in ("", -1):
            item = list(data[0])
            item[field] = wrong
            invalid(page, case, item)
    elif key == "domain":
        bad = {
            "bench": [("미정", 2, 0, True), ("기하", 2.1, 1, False)],
            "trip": [("0원", "B", 0), ("소수", "C", 1.25)],
            "stock": [("가격", 1, 4, 0), ("소수", 0, 2.3, 5)],
        }
        for item in bad[case]:
            invalid(page, case, item)
        add(page, case, data[0])
        expect_names(page, names[:1])
        err = loc("#error")
        need(not err.is_visible() or not err.inner_text().strip(), "stale-error")
        if case != "trip":
            invalid(page, case, ("  " + names[0] + "  ", *data[2][1:]), names[:1])
    elif key == "literal":
        literal = "<b>테스트</b> & Co"
        add(page, case, ("  " + literal + "  ", *data[0][1:]))
        need(
            rows(page).count() == 1 and literal in rows(page).first.inner_text(),
            "html-in-name",
        )
        if case != "trip":
            invalid(page, case, (literal, *data[2][1:]), [literal])
    elif key == "label":
        seed(page, case)
        for name in fields:
            labels = loc(f'label[for="{name}"]:visible')
            need(
                any(label.inner_text().strip() for label in labels.all()),
                "unlabelled-" + name,
            )
    elif key == "keyboard":
        fill(page, case, data[0])
        for _ in range(35):
            if loc("button#add:focus").count():
                break
            page.keyboard.press("Tab")
        need(loc("button#add:focus").count() == 1, "focus")
        page.keyboard.press("Enter")
        expect_names(page, names[:1])
    elif key in ("mobile", "desktop"):
        seed(page, case)
        page.evaluate("document.fonts.ready.then(()=>true)")
        need(
            page.evaluate(
                "document.documentElement.scrollWidth <= window.innerWidth+1"
            ),
            "horizontal-scroll",
        )
        for name in names:
            find(page, name)
    else:
        extension(page, case, key)


def extension(page, case, key):
    loc = page.locator
    if case == "bench":
        series = [
            ("바탕", 1, "3", True),
            ("빠름", 9, "2.8", False),
            ("비교군", 120, "7", True),
        ]
        for item in series:
            add(page, case, item)

        def ratios(base, cases):
            need(loc("#base").input_value() == base[0], "base")
            for item in cases:
                ratio = (item[1] / float(item[2])) / (base[1] / float(base[2]))
                num(find(page, item[0]).locator(".ratio"), f"{ratio:.2f}", places=True)

        if key == "choose":
            ratios(series[0], series)
            select(page, "base", "비교군")
            ratios(series[2], series)
        elif key == "hold":
            select(page, "base", "빠름")
            setcheck(page, "only", True)
            expect_names(page, ["바탕", "비교군"])
            ratios(series[1], series[::2])
            page.reload(wait_until="load")
            setcheck(page, "only", False)
            ratios(series[1], series)
        elif key == "fallback":
            select(page, "base", "빠름")
            erase(page, "빠름")
            ratios(series[0], series[::2])
            erase(page, "바탕")
            ratios(series[-1], series[-1:])
            erase(page, "비교군")
            expect_names(page, [])
            add(page, case, series[-1])
            ratios(series[-1], series[-1:])
        else:
            raise ValueError(key)
    elif case == "trip":
        items = [
            ("긴 의자", "A", 1001, "BC"),
            ("세탁", "B", 501, "C"),
            ("장보기", "C", 103, "AC"),
        ]

        def everyone():
            need(
                all(loc("#inc" + who).is_checked() for who in "ABC"), "all-participants"
            )

        if key == "none":
            everyone()
            invalid(page, case, items[0][:3], people="")
            add(page, case, items[0][:3], people="BC")
            everyone()
            expect_names(page, [items[0][0]])
            need(
                not loc("#error").is_visible()
                or not loc("#error").inner_text().strip(),
                "stale-error",
            )
            return
        if key not in ("split", "restore"):
            raise ValueError(key)
        current = items[:1] if key == "split" else items
        for item in current:
            add(page, case, item[:3], people=item[3])
        if key == "restore":
            page.reload(wait_until="load")
        for name, _, _, group in current:
            text = find(page, name).inner_text()
            need(
                all({"A": "지우", "B": "민수", "C": "수아"}[k] in text for k in group),
                "participant-names",
            )
        balances(page, current)
    elif case == "stock":
        add(page, case, ("원두", 2, 10, 300), pack=3)
        if key == "pack":
            need(loc("#pack").input_value() == "1", "default-pack")
            invalid(page, case, ("불량", 1, 2, 3), ["원두"], pack=0)
            invalid(page, case, ("정수", 1, 2, 3), ["원두"], pack="1.25")
            add(page, case, ("차", 4, 10, 130), pack=3)
            for name, n, c in [("원두", 9, 2700), ("차", 6, 780)]:
                row = find(page, name)
                num(row.locator(".need"), n)
                num(row.locator(".cost"), c)
            num(loc("#total"), 3480)
        elif key == "receive":
            add(page, case, ("판매용 컵", 5, 9, 50), pack=4)
            setcheck(page, "only", True)
            find(page, "원두").locator("button.receive").click()
            expect_names(page, ["판매용 컵"])
            num(loc("#total"), 200)
            setcheck(page, "only", False)
            row = find(page, "원두")
            num(row.locator(".now"), 11)
            num(row.locator(".need"), 0)
        elif key == "again":
            find(page, "원두").locator("button.receive").click()
            page.reload(wait_until="load")
            row = find(page, "원두")
            num(row.locator(".now"), 11)
            button = row.locator("button.receive")
            if button.count() and button.is_visible() and button.is_enabled():
                button.click()
            num(find(page, "원두").locator(".now"), 11)
            num(loc("#total"), 0)
        else:
            raise ValueError(key)
    else:
        raise ValueError(case)
