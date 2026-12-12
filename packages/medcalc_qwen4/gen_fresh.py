"""Fresh MedCalc-style items with exact answers, from code.

Each item: a patient note (narrative, with mixed units and a distractor value
recorded after treatment), a question in MedCalc-Bench wording, the ground truth,
and the +-5% bounds MedCalc-Bench uses for decimals. Dates/tuples are exact.

    python gen_fresh.py --n 300 --seed 1234 --out fresh.jsonl
"""
import argparse, datetime as dt, json, math, random

ADMIT = "You should use the patient's medical values and health status when they were first admitted to the hospital prior to any treatment."
COMPLAINTS = ["shortness of breath", "abdominal pain", "fatigue and poor appetite", "chest discomfort",
              "dizziness", "fever and chills", "leg swelling", "confusion", "nausea and vomiting", "palpitations"]
HISTORY = ["hypertension", "type 2 diabetes", "hyperlipidemia", "COPD", "hypothyroidism", "chronic kidney disease",
           "atrial fibrillation", "osteoarthritis", "asthma", "no significant past history"]


def demo(r, sex=None, age=None):
    sex = sex or r.choice(["male", "female"])
    age = age if age is not None else r.randint(19, 88)
    noun = "man" if sex == "male" else "woman"
    return sex, age, noun


def height_text(r, cm):
    if r.random() < 0.5:
        return f"{cm:.0f} cm", cm
    inches = round(cm / 2.54)
    return f"{inches // 12} ft {inches % 12} in", inches * 2.54


def weight_text(r, kg):
    if r.random() < 0.5:
        return f"{kg:.1f} kg", kg
    lb = round(kg * 2.20462)
    return f"{lb} lb", lb * 0.453592


def narrative(r, sex, age, noun, findings, later):
    """findings: list of sentences on admission; later: sentences after treatment (distractors)."""
    s = [f"A {age}-year-old {noun} with a history of {r.choice(HISTORY)} presented to the emergency department with "
         f"{r.randint(2, 10)} days of {r.choice(COMPLAINTS)}."]
    r.shuffle(findings)
    s.append("On admission, " + " ".join(findings))
    if later:
        s.append(f"After {r.randint(2, 6)} days of treatment, " + " ".join(later))
    return " ".join(s)


def dec(v, tol=0.05):
    return {"answer": round(v, 5), "lower": round(v * (1 - tol) if v >= 0 else v * (1 + tol), 5),
            "upper": round(v * (1 + tol) if v >= 0 else v * (1 - tol), 5), "type": "decimal"}


# ---------------------------------------------------------------- calculators
def bmi(r):
    sex, age, noun = demo(r)
    cm = r.uniform(150, 195); kg = r.uniform(45, 140)
    ht, cm = height_text(r, cm); wt, kg = weight_text(r, kg)
    later = [f"her weight was {kg * r.uniform(0.9, 0.97):.1f} kg." if sex == "female" else f"his weight was {kg * r.uniform(0.9, 0.97):.1f} kg."]
    note = narrative(r, sex, age, noun, [f"height was {ht} and weight was {wt}.", f"blood pressure was {r.randint(100, 170)}/{r.randint(60, 100)} mmHg."], later)
    return "Body Mass Index (BMI)", note, f"What is the patient's BMI in terms of kg/m²? {ADMIT}", dec(kg / (cm / 100) ** 2)


def map_(r):
    sex, age, noun = demo(r)
    sbp, dbp = r.randint(90, 200), r.randint(50, 115)
    dbp = min(dbp, sbp - 20)
    note = narrative(r, sex, age, noun, [f"blood pressure was {sbp}/{dbp} mmHg and heart rate {r.randint(55, 130)} bpm."],
                     [f"blood pressure improved to {sbp - r.randint(10, 30)}/{dbp - r.randint(5, 15)} mmHg."])
    return "Mean Arterial Pressure (MAP)", note, f"What is patient's mean arterial pressure in mm Hg? {ADMIT}", dec(sbp / 3 + 2 * dbp / 3)


def anion_gap(r):
    sex, age, noun = demo(r)
    na, cl, hco3 = r.randint(125, 150), r.randint(90, 115), r.randint(8, 30)
    note = narrative(r, sex, age, noun, [f"labs showed sodium {na} mmol/L, chloride {cl} mmol/L, bicarbonate {hco3} mmol/L, and potassium {r.uniform(3, 5.8):.1f} mmol/L."],
                     [f"repeat sodium was {na + r.randint(1, 5)} mmol/L and bicarbonate {min(hco3 + r.randint(2, 8), 30)} mmol/L."])
    return "Anion Gap", note, f"What is the patient's anion gap in terms of mEq/L? {ADMIT}", dec(na - (cl + hco3))


def serum_osm(r):
    sex, age, noun = demo(r)
    na, bun, glu = r.randint(125, 160), r.randint(6, 90), r.randint(70, 700)
    note = narrative(r, sex, age, noun, [f"sodium was {na} mEq/L, blood urea nitrogen {bun} mg/dL, and glucose {glu} mg/dL."],
                     [f"glucose fell to {max(80, glu - r.randint(50, 300))} mg/dL."])
    return "Serum Osmolality", note, f"What is the patient's serum osmolality in terms of mOsm/kg? You may take the alcohol content as 0 mg/dL. {ADMIT}", dec(2 * na + bun / 2.8 + glu / 18)


def ibw(r):
    sex, age, noun = demo(r)
    ht, cm = height_text(r, r.uniform(152, 198))
    note = narrative(r, sex, age, noun, [f"the patient measured {ht} tall and weighed {r.uniform(50, 130):.0f} kg."], [])
    base = 50 if sex == "male" else 45.5
    return "Ideal Body Weight", note, f"Using the Ideal Body Weight Formula, what is the patient's ideal body weight in terms of kg? {ADMIT}", dec(base + 2.3 * (cm / 2.54 - 60))


def bsa(r):
    sex, age, noun = demo(r)
    ht, cm = height_text(r, r.uniform(150, 195)); wt, kg = weight_text(r, r.uniform(45, 130))
    note = narrative(r, sex, age, noun, [f"height {ht}, weight {wt}."], [f"weight was {kg * 0.95:.1f} kg."])
    return "Body Surface Area Calculator", note, f"What is the patient's body surface area? Please output your answer in terms of m². {ADMIT}", dec(math.sqrt(kg * cm / 3600))


def mdrd(r):
    sex, age, noun = demo(r)
    black = r.random() < 0.25
    scr = round(r.uniform(0.6, 6.0), 2)
    race = "African American " if black else ""
    note = narrative(r, sex, age, f"{race}{noun}", [f"serum creatinine was {scr} mg/dL and BUN {r.randint(10, 80)} mg/dL."],
                     [f"creatinine improved to {max(0.5, scr - r.uniform(0.2, 1.0)):.2f} mg/dL."])
    v = 175 * scr ** -1.154 * age ** -0.203 * (1.212 if black else 1) * (0.742 if sex == "female" else 1)
    return "MDRD GFR Equation", note, f"Using the MDRD GFR Equation, what is the patient's Glomerular Filtration Rate (GFR) in terms of mL/min/1.73 m²? If the patient is black, please use the MDRD GFR Equation for Blacks. {ADMIT}", dec(v)


def ckd_epi(r):
    sex, age, noun = demo(r)
    scr = round(r.uniform(0.5, 5.0), 2)
    note = narrative(r, sex, age, noun, [f"serum creatinine was {scr} mg/dL."], [f"creatinine was {scr + r.uniform(0.1, 0.6):.2f} mg/dL."])
    if sex == "female":
        A, B, g = 0.7, (-0.241 if scr <= 0.7 else -1.2), 1.012
    else:
        A, B, g = 0.9, (-0.302 if scr <= 0.9 else -1.2), 1.0
    v = 142 * (scr / A) ** B * 0.9938 ** age * g
    return "CKD-EPI Equations for Glomerular Filtration Rate", note, f"Using the 2021 CKD-EPI Creatinine equation, what is the patient's Glomerular Filtration Rate (GFR) in terms of mL/min/1.73 m²? {ADMIT}", dec(v)


def ldl(r):
    sex, age, noun = demo(r)
    tc, hdl, tg = r.randint(150, 320), r.randint(25, 85), r.randint(60, 380)
    note = narrative(r, sex, age, noun, [f"a fasting lipid panel showed total cholesterol {tc} mg/dL, HDL {hdl} mg/dL, and triglycerides {tg} mg/dL."], [])
    return "LDL Calculated", note, f"What is the patient's LDL cholestrol concentration? Please outuput your answer in terms of mg/dL. {ADMIT}", dec(tc - hdl - tg / 5)


def calcium_corr(r):
    sex, age, noun = demo(r)
    ca, alb = round(r.uniform(6.5, 10.5), 1), round(r.uniform(1.5, 4.5), 1)
    note = narrative(r, sex, age, noun, [f"serum calcium was {ca} mg/dL and albumin {alb} g/dL."], [f"albumin was {alb + 0.4:.1f} g/dL."])
    return "Calcium Correction for Hypoalbuminemia", note, f"Using the Calcium Correction for Hypoalbuminemia formula, what is the patient's corrected calcium in mg/dL? Your may set your normal albumin concentration to be 4 g/dL. {ADMIT}", dec(0.8 * (4 - alb) + ca)


def na_corr(r):
    sex, age, noun = demo(r)
    na, glu = r.randint(118, 145), r.randint(150, 900)
    note = narrative(r, sex, age, noun, [f"sodium was {na} mmol/L and glucose {glu} mg/dL."], [f"glucose was {max(100, glu // 2)} mg/dL."])
    return "Sodium Correction for Hyperglycemia", note, f"What is the patient's corrected sodium concentration in terms of mEq/L? {ADMIT}", dec(na + 0.024 * (glu - 100))


def cockcroft(r):
    sex, age, noun = demo(r)
    ht, cm = height_text(r, r.uniform(150, 192)); wt, kg = weight_text(r, r.uniform(45, 130))
    scr = round(r.uniform(0.6, 4.0), 2)
    note = narrative(r, sex, age, noun, [f"height {ht}, weight {wt}, serum creatinine {scr} mg/dL."], [])
    b = kg / (cm / 100) ** 2
    ibw_ = (50 if sex == "male" else 45.5) + 2.3 * (cm / 2.54 - 60)
    if b < 18.5:
        w = kg
    elif b < 25:
        w = min(ibw_, kg)
    else:
        w = ibw_ + 0.4 * (kg - ibw_)
    v = (140 - age) * w * (1 if sex == "male" else 0.85) / (72 * scr)
    q = ("What is the patient's Creatinine Clearance using the Cockroft-Gault Equation in terms of mL/min? You should use the patient's adjusted body weight in kg instead of the patient's actual body weight if the patient is overweight or obese based on their BMI. If the patient's BMI's normal, set their adjusted body weight to the minimum of the ideal body and actual weight. If the patient is underweight, please set their adjusted body weight to their actual body weight. " + ADMIT)
    return "Creatinine Clearance (Cockcroft-Gault Equation)", note, q, dec(v)


def fib4(r):
    sex, age, noun = demo(r)
    ast, alt, plt = r.randint(15, 300), r.randint(10, 300), r.randint(40, 400)
    note = narrative(r, sex, age, noun, [f"AST was {ast} U/L, ALT {alt} U/L, and platelet count {plt} x10^9/L."], [f"AST was {max(15, ast - 40)} U/L."])
    return "Fibrosis-4 (FIB-4) Index for Liver Fibrosis", note, f"What is the patient's Fibrosis-4 (FIB-4) index? {ADMIT}", dec(age * ast / (plt * math.sqrt(alt)))


def homa(r):
    sex, age, noun = demo(r)
    ins, glu = round(r.uniform(2, 40), 1), r.randint(70, 250)
    note = narrative(r, sex, age, noun, [f"fasting insulin was {ins} µIU/mL and fasting glucose {glu} mg/dL."], [])
    return "HOMA-IR (Homeostatic Model Assessment for Insulin Resistance)", note, f"What is the patient's HOMA-IR score? {ADMIT}", dec(ins * glu / 405)


def qtc(r):
    hr, qt = r.randint(45, 170), r.randint(300, 560)
    kind = r.choice(["Bazett", "Fridericia", "Framingham", "Hodges", "Rautaharju"])
    rr = 60 / hr
    v = {"Bazett": qt / math.sqrt(rr), "Fridericia": qt / rr ** (1 / 3), "Framingham": qt + 154 * (1 - rr),
         "Hodges": qt + 1.75 * (hr - 60), "Rautaharju": qt * (120 + hr) / 180}[kind]
    note = f"A patient has a heart rate of {hr} bpm and a QT interval of {qt} msec."
    return f"QTc {kind} Calculator", note, f"Using the {kind} Formula for corrected QT interval, what is the patient's corrected QT interval in terms of msec?", dec(v)


def target_weight(r):
    cm, b = r.randint(150, 200), round(r.uniform(18.5, 30), 1)
    note = f"Patient has a height of {cm} cm and their target BMI is {b} kg/m^2."
    return "Target weight", note, "Based on the patient's height and target BMI, what is the patient's target weight in kg?", dec(b * (cm / 100) ** 2)


def rand_date(r):
    return dt.date(2010, 1, 1) + dt.timedelta(days=r.randint(0, 5000))


def due_date(r):
    lmp, cyc = rand_date(r), r.randint(21, 35)
    edd = lmp + dt.timedelta(weeks=40) + dt.timedelta(days=cyc - 28)
    note = f"The patient's last menstrual period was on {lmp:%m/%d/%Y}. Her cycle length is {cyc} days."
    return "Estimated Due Date", note, "Using Naegele's Rule for estimated due date based on the last menstrual period and cycle length, what is the the patient's estimated due date? Your response should be in the format of M/D/Y (ie 08/31/2023, 07/03/2000) with just the date and no other text.", {"answer": f"{edd:%m/%d/%Y}", "type": "date"}


def conception(r):
    lmp = rand_date(r)
    note = f"The patient's last menstrual period was on {lmp:%m/%d/%Y}. Her cycle length is {r.randint(25, 32)} days."
    return "Estimated of Conception", note, "Based on the patient's last menstrual period, what is the the patient's estimated date of conception? Your answer should be in the format of M/D/Y (ie 08/31/2023, 07/03/2000) with just the date and not other text.", {"answer": f"{lmp + dt.timedelta(weeks=2):%m/%d/%Y}", "type": "date"}


def gest_age(r):
    lmp = rand_date(r); gap = r.randint(1, 290); today = lmp + dt.timedelta(days=gap)
    note = f"The patient's last menstrual period was on {lmp:%m/%d/%Y}. Today's date is {today:%m/%d/%Y}."
    return "Estimated Gestational Age", note, "Based on the patient's last menstrual period, what is the patient's estimated gestational age? Your answer should be a tuple, specifying the number of weeks and days (i.e. (4 weeks, 3 days), (0 weeks, 5 days), (1 week, 5 days), (8 weeks, 0 days)).", {"answer": [gap // 7, gap % 7], "type": "tuple"}


CALCS = [bmi, map_, anion_gap, serum_osm, ibw, bsa, mdrd, ckd_epi, ldl, calcium_corr, na_corr, cockcroft,
         fib4, homa, qtc, target_weight, due_date, conception, gest_age]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--out", default="fresh.jsonl")
    a = ap.parse_args()
    r = random.Random(a.seed)
    with open(a.out, "w") as f:
        for i in range(a.n):
            name, note, q, gt = CALCS[i % len(CALCS)](r)
            f.write(json.dumps({"id": f"fresh-{a.seed}-{i}", "calculator": name, "note": note, "question": q, **gt}) + "\n")


if __name__ == "__main__":
    main()
