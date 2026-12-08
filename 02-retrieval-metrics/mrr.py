golden_set = [
    {"query": "How many sick leaves do I get?",
     "retrieved": ["sick_leave","holiday_list", "wfh_policy"],
     "relevant": {"sick_leave"}},

    {"query": "Can I work from home on Fridays?",
     "retrieved": [ "laptop_policy", "holiday_list","wfh_policy"],
     "relevant": {"wfh_policy"}},

    {"query": "How do I claim travel expenses?",
     "retrieved": ["laptop_policy", "holiday_list", "wfh_policy"],
     "relevant": {"travel_reimbursement"}},

     {"query": "Which laptop can I request?",
    "retrieved": ["wfh_policy", "holiday_list", "sick_leave", "laptop_policy", "travel_reimbursement"],
    "relevant": {"laptop_policy"}},
    {"query": "What is the company's share price today?",
    "retrieved": ["holiday_list", "travel_reimbursement", "wfh_policy"],
    "relevant": set()},
]

def reciprocal_rank(retrieved, relevant,k=None):
    if not relevant:
        return None
    top_k_retrieved = retrieved[:k] if k is not None else retrieved
    for i, chunk_id in enumerate(top_k_retrieved):
        if chunk_id in relevant:
            return 1 / (i + 1)
    return 0

def recall(retrieved, relevant, k=None):
    if not relevant:
        return None
    top_k_retrieved = retrieved[:k] if k is not None else retrieved
    # print(top_k_retrieved)
    true_positives = len(set(top_k_retrieved) & set(relevant))
    # true_positives = len(set(retrieved) & set(relevant))
    return true_positives / len(relevant)
# def precision(retrieved, relevant, k):
#     if not retrieved:
#         return 0.0
#     top_k_retrieved = retrieved[:k] if k is not None else retrieved
#     false_positives = len(set(top_k_retrieved) - set(relevant))
#     true_positives = len(set(top_k_retrieved) & set(relevant))
#     return true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0.0

def precision(retrieved, relevant, k=None):
    top_k = retrieved[:k] if k is not None else retrieved
    # print(top_k)
    if not top_k:
        return 0.0
    return len(set(top_k) & set(relevant)) / len(set(top_k)) # --> FP + TP 


def f1_score(retrieved, relevant,k=None):
    p = precision(retrieved, relevant, k=k)
    r = recall(retrieved, relevant, k=k)
    if r is None:
        return None

    if p + r == 0:
        return 0.0
    return 2 * (p * r) / (p + r)

def fmt(x):
    return "-" if x is None else f"{x:.2f}"

scores = []
for row in golden_set:
    rr = reciprocal_rank(row["retrieved"], row["relevant"], k=3 )
    scores.append(rr)
    p = precision(row["retrieved"], row["relevant"], k=3)
    r = recall(row["retrieved"], row["relevant"], k=3)
    f1 = f1_score(row["retrieved"], row["relevant"], k=3)
    # print(f"{p:.2f}  {r:.2f}  {f1:.2f}  {row['query']}")
    fmt_p = fmt(p)
    fmt_r = fmt(r)      
    fmt_f1 = fmt(f1)
    print(f"{fmt(p)} {fmt(r)} {fmt(f1)} {row['query']}")
    print(f"{fmt(rr)} {row['query']}")
    

    # print(f"{rr:.2f}  {row['query']}")
valid = [s for s in scores if s is not None]
mrr = sum(valid) / len(valid)
print(f"\nMRR = {mrr:.2f}")



# print("\nPrecision, Recall, F1 for each query:")
# for row in golden_set:
#     p = precision(row["retrieved"], row["relevant"])
#     r = recall(row["retrieved"], row["relevant"])
#     f1 = f1_score(row["retrieved"], row["relevant"])
#     print(f"{p:.2f}  {r:.2f}  {f1:.2f}  {row['query']}")