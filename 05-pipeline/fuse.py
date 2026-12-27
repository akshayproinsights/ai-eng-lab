"""Merge several rankings into one with Reciprocal Rank Fusion (RRF)."""


def rrf(rankings, k=60, top_n=50):
    """rankings = lists of chunk ids, best first. Returns one merged list of ids."""
    raise NotImplementedError("your part")


def check_rrf():
    bm25 = ["a", "c", "b"]
    dense = ["d", "e", "b"]
    assert rrf([bm25, dense])[0] == "b"                      # 3rd in both beats 1st in one
    assert rrf([bm25, dense]) == ["b", "a", "d", "c", "e"]   # equal scores: id A to Z
    assert rrf([bm25]) == bm25                               # one list keeps its order
    assert rrf([bm25, []]) == bm25                           # an empty list changes nothing
    assert rrf([bm25, dense], top_n=2) == ["b", "a"]


if __name__ == "__main__":
    check_rrf()
    print("rrf ok")
