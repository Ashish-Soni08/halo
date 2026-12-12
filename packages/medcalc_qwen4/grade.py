"""Exact grading for MedCalc-Bench (Verified) rows and fresh generator rows."""
import re, ast

SYSTEM = ("You are a clinical calculation assistant. Read the patient note, pick the right formula or scoring rule, "
          "extract the values, and compute the answer. End your reply with one line 'ANSWER: <value>' where value is "
          "a number, a date MM/DD/YYYY, or (weeks, days) as the question asks.")

def final_answer(text):
    m = re.findall(r'ANSWER:\s*\**\s*(.+)', text or '')
    return m[-1].strip() if m else None

def _nums(s):
    return [float(x) for x in re.findall(r'-?\d+(?:\.\d+)?', s.replace(',', ''))]

def grade(row, text):
    """row keys: type ('decimal'|'integer'|'date'|'tuple'), answer, lower, upper. Returns (correct, parsed)."""
    a = final_answer(text)
    if a is None:
        return False, None
    t = row['type']
    if t in ('decimal', 'integer'):
        v = _nums(a)
        return (bool(v) and float(row['lower']) <= v[0] <= float(row['upper'])), a
    if t == 'date':
        d = re.findall(r'(\d{1,2})/(\d{1,2})/(\d{4})', a)
        g = re.findall(r'(\d{1,2})/(\d{1,2})/(\d{4})', str(row['answer']))
        return (bool(d) and bool(g) and tuple(map(int, d[0])) == tuple(map(int, g[0]))), a
    if t == 'tuple':
        want = [int(x) for x in _nums(str(row['answer']))][:2]
        got = [int(x) for x in _nums(a)][:2]
        return got == want, a
    raise ValueError(t)

def from_medcalc(r):
    """Normalise a MedCalc-Bench row (dict) to the grading schema."""
    ot = r['Output Type']
    ans = str(r['Ground Truth Answer'])
    if ot == 'date' and 'week' in ans:
        t = 'tuple'
    elif ot == 'date':
        t = 'date'
    else:
        t = 'decimal'
    return {'id': f"test-{r['Row Number']}", 'calculator': r['Calculator Name'], 'category': r['Category'],
            'note': r['Patient Note'], 'question': r['Question'], 'type': t, 'answer': ans,
            'lower': r['Lower Limit'], 'upper': r['Upper Limit']}

def user_prompt(row):
    return row['note'] + "\n\nQuestion: " + row['question']
