from app.retrieve import reciprocal_rank_fusion


def test_items_in_both_lists_win():
    # id 3 is in both rankings; it should beat ids that appear in only one
    scores = reciprocal_rank_fusion([[1, 2, 3], [3, 4, 5]])
    assert scores[3] > scores[1]
    assert scores[3] > scores[5]


def test_higher_rank_scores_higher():
    scores = reciprocal_rank_fusion([[10, 20, 30]])
    assert scores[10] > scores[20] > scores[30]
