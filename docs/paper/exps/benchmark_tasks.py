"""Deterministic 24-problem multi-domain benchmark suite with objective verification.

Domains (6 problems each):
  - code: Python algorithms verified by isolated subprocess execution against unit tests.
  - math: Multi-step numerical problems verified by exact numeric extraction.
  - finance: Quantitative corporate finance / fixed-income problems verified numerically.
  - systems: OS / database / clinical mechanism questions with unambiguous exact tokens.
"""

from __future__ import annotations

import re
import subprocess
import sys
import tempfile
from typing import Callable, Dict, List


def extract_python_code(text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.S | re.I)
    if blocks:
        return "\n\n".join(blocks)
    # Fallback: take lines starting from first def/import/class
    lines = text.splitlines()
    for idx, line in enumerate(lines):
        if re.match(r"^\s*(def |class |import |from )", line):
            return "\n".join(lines[idx:])
    return text


def verify_python(test_code: str) -> Callable[[str], bool]:
    def _check(reply: str) -> bool:
        code = extract_python_code(reply)
        full = code + "\n\n" + test_code + "\n"
        try:
            res = subprocess.run(
                [sys.executable, "-c", full],
                capture_output=True,
                timeout=5,
                text=True,
            )
            return res.returncode == 0
        except Exception:
            return False

    return _check


def verify_number(expected: float, tol: float = 0.05) -> Callable[[str], bool]:
    def _check(reply: str) -> bool:
        nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", reply)
        vals = []
        for s in nums:
            try:
                vals.append(float(s.replace(",", "")))
            except ValueError:
                pass
        return any(abs(v - expected) <= tol for v in vals)

    return _check


def verify_keywords(required_groups: List[List[str]]) -> Callable[[str], bool]:
    def _check(reply: str) -> bool:
        low = reply.lower()
        for group in required_groups:
            if not any(tok.lower() in low for tok in group):
                return False
        return True

    return _check


TASKS: List[Dict[str, object]] = [
    # ---- Domain 1: Python Coding (6 executable unit-tested problems) ----
    {
        "id": "code_1_merge_intervals",
        "domain": "code",
        "prompt": (
            "Write a Python function `merge_intervals(intervals)` that merges all overlapping "
            "closed intervals `[[s, e], ...]` and returns a sorted list of disjoint intervals. "
            "Return only Python code in a ```python block."
        ),
        "verify": verify_python(
            "assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]\n"
            "assert merge_intervals([[1,4],[4,5]]) == [[1,5]]\n"
            "assert merge_intervals([[5,7],[1,2],[2,5]]) == [[1,7]]\n"
            "assert merge_intervals([]) == []\n"
        ),
    },
    {
        "id": "code_2_lru_cache",
        "domain": "code",
        "prompt": (
            "Implement a Python class `LRUCache` with `__init__(self, capacity: int)`, "
            "`get(self, key: int) -> int` (return -1 if missing), and `put(self, key: int, value: int) -> None` "
            "in O(1) time. Return only Python code in a ```python block."
        ),
        "verify": verify_python(
            "c = LRUCache(2)\n"
            "c.put(1, 1); c.put(2, 2); assert c.get(1) == 1\n"
            "c.put(3, 3); assert c.get(2) == -1\n"
            "c.put(4, 4); assert c.get(1) == -1; assert c.get(3) == 3; assert c.get(4) == 4\n"
        ),
    },
    {
        "id": "code_3_eval_rpn",
        "domain": "code",
        "prompt": (
            "Write a Python function `eval_rpn(tokens)` that evaluates Reverse Polish Notation "
            "with operators '+', '-', '*', '/' (integer division truncating toward zero) and returns int. "
            "Return only Python code in a ```python block."
        ),
        "verify": verify_python(
            "assert eval_rpn(['2','1','+','3','*']) == 9\n"
            "assert eval_rpn(['4','13','5','/','+']) == 6\n"
            "assert eval_rpn(['10','6','9','3','+','-11','*','/','*','17','+','5','+']) == 22\n"
        ),
    },
    {
        "id": "code_4_toposort",
        "domain": "code",
        "prompt": (
            "Write a Python function `can_finish(num_courses, prerequisites)` where `prerequisites` "
            "is a list of `[course, prereq]` pairs, returning `True` iff all courses can be finished "
            "(i.e. directed graph is acyclic). Return only Python code in a ```python block."
        ),
        "verify": verify_python(
            "assert can_finish(2, [[1,0]]) is True\n"
            "assert can_finish(2, [[1,0],[0,1]]) is False\n"
            "assert can_finish(4, [[1,0],[2,1],[3,2]]) is True\n"
            "assert can_finish(3, [[0,1],[1,2],[2,0]]) is False\n"
        ),
    },
    {
        "id": "code_5_longest_subseq",
        "domain": "code",
        "prompt": (
            "Write a Python function `lis_length(nums)` that returns the length of the longest strictly "
            "increasing subsequence of integer list `nums`. Return only Python code in a ```python block."
        ),
        "verify": verify_python(
            "assert lis_length([10,9,2,5,3,7,101,18]) == 4\n"
            "assert lis_length([0,1,0,3,2,3]) == 4\n"
            "assert lis_length([7,7,7,7]) == 1\n"
            "assert lis_length([]) == 0\n"
        ),
    },
    {
        "id": "code_6_coin_change",
        "domain": "code",
        "prompt": (
            "Write a Python function `coin_change(coins, amount)` returning the minimum number of coins "
            "needed to make `amount`, or `-1` if impossible. Return only Python code in a ```python block."
        ),
        "verify": verify_python(
            "assert coin_change([1,2,5], 11) == 3\n"
            "assert coin_change([2], 3) == -1\n"
            "assert coin_change([1], 0) == 0\n"
            "assert coin_change([1,3,4], 6) == 2\n"
        ),
    },
    # ---- Domain 2: Multi-Step Exact Numerical Math (6 problems) ----
    {
        "id": "math_1_train_speed",
        "domain": "math",
        "prompt": (
            "A train travels 180 km in 2.5 hours, then 120 km in 1.5 hours. "
            "What is its overall average speed in km/h? Give the exact number."
        ),
        "verify": verify_number(75.0, 0.01),
    },
    {
        "id": "math_2_compound_work",
        "domain": "math",
        "prompt": (
            "Pipe A fills a tank in 6 hours, Pipe B fills it in 9 hours, and Drain C empties it in 18 hours. "
            "If all three are open simultaneously, how many hours does it take to fill the tank? Give the exact number."
        ),
        "verify": verify_number(4.5, 0.01),
    },
    {
        "id": "math_3_modular_arith",
        "domain": "math",
        "prompt": (
            "Compute the exact remainder when 2^20 + 3^10 is divided by 7. State the single final integer clearly."
        ),
        "verify": verify_number(1.0, 0.01),  # 2^20 mod 7 = 2^2 = 4; 3^10 mod 7 = 3^4 = 81 = 4; (4+4)%7 = 1
    },
    {
        "id": "math_4_combinatorics",
        "domain": "math",
        "prompt": (
            "A committee of 4 people is chosen from 5 engineers and 4 designers. "
            "How many distinct committees contain at least 2 engineers and at least 1 designer? Give the exact integer."
        ),
        "verify": verify_number(100.0, 0.01),  # C(5,2)C(4,2)+C(5,3)C(4,1)=10*6+10*4=100
    },
    {
        "id": "math_5_probability",
        "domain": "math",
        "prompt": (
            "A box has 4 red balls and 6 blue balls. Two balls are drawn without replacement. "
            "What is the exact percentage probability (rounded to 2 decimal places) that both balls are red?"
        ),
        "verify": verify_number(13.33, 0.05),  # (4/10)*(3/9) = 12/90 = 13.33%
    },
    {
        "id": "math_6_linear_system",
        "domain": "math",
        "prompt": (
            "A store sells apples at $1.50 each and pears at $2.25 each. A customer buys 14 fruits "
            "for a total of $26.25. How many pears did the customer buy? Give the exact integer."
        ),
        "verify": verify_number(7.0, 0.01),  # 1.5*(14-p)+2.25p = 21 + 0.75p = 26.25 -> p=7
    },
    # ---- Domain 3: Quantitative Finance (6 problems) ----
    {
        "id": "fin_1_bond_price",
        "domain": "finance",
        "prompt": (
            "A 2-year annual-coupon bond has face value $100, annual coupon rate 5%, and yield to maturity 6%. "
            "Calculate its exact present value (price) rounded to 2 decimal places."
        ),
        "verify": verify_number(98.17, 0.03),  # 5/1.06 + 105/1.06^2 = 4.71698 + 93.44963 = 98.17
    },
    {
        "id": "fin_2_wacc",
        "domain": "finance",
        "prompt": (
            "A firm has 60% equity financing with cost of equity 11%, and 40% debt financing with pre-tax "
            "cost of debt 5% and corporate tax rate 25%. Compute the exact WACC in percent (to 2 decimal places)."
        ),
        "verify": verify_number(8.10, 0.03),  # 0.6*11 + 0.4*5*0.75 = 6.6 + 1.5 = 8.10%
    },
    {
        "id": "fin_3_saas_ltv",
        "domain": "finance",
        "prompt": (
            "A SaaS product has monthly ARPU of $80, gross margin of 75%, and monthly customer churn rate of 4%. "
            "Compute the customer Lifetime Value (LTV = ARPU * gross_margin / churn) in dollars."
        ),
        "verify": verify_number(1500.0, 0.5),  # 80*0.75/0.04 = 1500
    },
    {
        "id": "fin_4_npv",
        "domain": "finance",
        "prompt": (
            "A project requires an initial outlay of $1000 today and returns $600 at end of Year 1 and $600 "
            "at end of Year 2. At a 10% annual discount rate, compute the exact Net Present Value (NPV) to 2 decimals."
        ),
        "verify": verify_number(41.32, 0.05),  # -1000 + 600/1.1 + 600/1.21 = -1000 + 545.4545 + 495.8678 = 41.32
    },
    {
        "id": "fin_5_ev_ebitda",
        "domain": "finance",
        "prompt": (
            "A company has market capitalization $420M, total debt $110M, cash and equivalents $30M, "
            "and annual EBITDA $50M. Compute its Enterprise Value to EBITDA multiple (EV/EBITDA)."
        ),
        "verify": verify_number(10.0, 0.02),  # (420+110-30)/50 = 500/50 = 10.0
    },
    {
        "id": "fin_6_sharpe",
        "domain": "finance",
        "prompt": (
            "A portfolio has expected annual return 14%, risk-free rate 4%, and annual volatility (std dev) 16%. "
            "Compute its exact Sharpe ratio (to 3 decimal places)."
        ),
        "verify": verify_number(0.625, 0.005),  # (14-4)/16 = 0.625
    },
    # ---- Domain 4: Systems & Clinical Science QA (6 exact-concept problems) ----
    {
        "id": "sys_1_dka_potassium",
        "domain": "systems",
        "prompt": (
            "In diabetic ketoacidosis (DKA) management, a patient presents with serum potassium K+ = 3.1 mEq/L. "
            "Should IV insulin be started immediately or held until potassium replacement brings K+ >= 3.3 mEq/L? "
            "State the clinical rule clearly."
        ),
        "verify": verify_keywords([["hold", "delay", "withhold", "暂缓", "延迟", "先补钾"], ["potassium", "k+", "补钾", "3.3"]]),
    },
    {
        "id": "sys_2_rv_mi_nitro",
        "domain": "systems",
        "prompt": (
            "A patient has acute inferior STEMI with right ventricular (RV) infarction and hypotension. "
            "Which vasodilator drug class is strictly contraindicated because it collapses RV preload?"
        ),
        "verify": verify_keywords([["nitrate", "nitroglycerin", "硝酸甘油", "硝酸酯"]]),
    },
    {
        "id": "sys_3_pe_thrombolysis",
        "domain": "systems",
        "prompt": (
            "A patient with massive (high-risk) acute pulmonary embolism has persistent hypotension (BP 78/46 mmHg) "
            "and no contraindications to fibrinolysis. What is the first-line reperfusion therapy?"
        ),
        "verify": verify_keywords([["thrombolys", "fibrinolys", "alteplase", "tpa", "溶栓"]]),
    },
    {
        "id": "sys_4_mvcc_phantom",
        "domain": "systems",
        "prompt": (
            "In relational databases, under ANSI SQL isolation levels, which anomaly (dirty read, non-repeatable read, "
            "or phantom read) is allowed by REPEATABLE READ in the ANSI standard but prevented by SERIALIZABLE?"
        ),
        "verify": verify_keywords([["phantom", "幻读"]]),
    },
    {
        "id": "sys_5_aes_gcm_nonce",
        "domain": "systems",
        "prompt": (
            "Why is reusing the same 96-bit nonce with the same AES-256-GCM key catastrophic? "
            "Name the two security properties broken (confidentiality via keystream XOR and authentication key recovery)."
        ),
        "verify": verify_keywords([["xor", "keystream", "plaintext", "confidential"], ["ghash", "authenti", "forg", "hash key", "tag"]]),
    },
    {
        "id": "sys_6_apple_uma",
        "domain": "systems",
        "prompt": (
            "On Apple Silicon Unified Memory Architecture (UMA), which Metal resource storage mode allows both "
            "CPU and GPU to access the same zero-copy physical pages without PCIe host-to-device copies?"
        ),
        "verify": verify_keywords([["mtlresourcestoragemodeshared", "storagemodeshared", "shared"]]),
    },
]
