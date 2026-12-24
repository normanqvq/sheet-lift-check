"""train_patches.py 的新选项：按组留出、只留出某些组、旧模型对比、扰动压力测试、训练时随机模糊、去掉某些组只训练。只用合成数据。"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "train"))
sys.path.insert(0, str(ROOT / "tests"))

import regions as rg  # noqa: E402
import train_patches as tp  # noqa: E402
from corner_world import Scene, render_both  # noqa: E402

FILM, LIT, BLACK, BLUR, WHITE = range(5)
KINDS = ("blur0.5", "blur1.0", "dim0.8")


# ======== 小工具 ======== #


def _const_scene(name, value, classes):
    """每个画面的小块是一个固定灰度，这样从训练集里的灰度就能看出用了哪些画面。"""
    classes = np.asarray(classes, np.int64)
    return (name, np.full((len(classes), 32, 32), value, np.uint8), classes)


def _random_scene(name, seed, classes):
    rng = np.random.default_rng(seed)
    classes = np.asarray(classes, np.int64)
    return (name, rng.integers(0, 256, (len(classes), 32, 32), dtype=np.uint8), classes)


def _cheap_net(seed=0):
    torch.manual_seed(seed)
    return tp.build_net().eval()


class TrainSpy:
    """替换 tp.train：记下每次训练用了哪些灰度（即哪些画面）和 blur，返回一个不用训练的网络。"""

    def __init__(self, value_of=None):
        self.value_of = value_of or {}
        self.calls = []

    def __call__(self, patches, classes, epochs=30, seed=0, device="cpu", blur=0.0):
        values = set(np.unique(np.asarray(patches)).tolist())
        names = {name for name, v in self.value_of.items() if v in values}
        self.calls.append({"names": names, "n": len(patches), "blur": blur})
        return _cheap_net(len(self.calls))


def _summed(net, scenes, kind=None):
    """几个画面合在一起的混淆矩阵（kind 不是 None 时先扰动）。"""
    total = np.zeros((5, 5), np.int64)
    for _, patches, classes in scenes:
        x = tp.perturb(patches, kind) if kind else patches
        total += tp.confusion_of(classes, tp.predict(net, x))
    return total


# 每类各 4 个小块，保证每一折的训练集里五类都有。
ALL5 = [c for c in range(5) for _ in range(4)]

# ======== 读分组文件 ======== #


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig"])
def test_read_groups_reads_scene_and_group(tmp_path, encoding):
    path = tmp_path / "组.csv"
    path.write_text("scene,group\n画面1,dark_a\ns2,dark_a\ns3,bright\n", encoding=encoding)
    assert tp.read_groups(path) == {"画面1": "dark_a", "s2": "dark_a", "s3": "bright"}


@pytest.mark.parametrize(
    "text, word",
    [
        ("name,group\ns1,g\n", "scene"),
        ("scene,team\ns1,g\n", "group"),
    ],
)
def test_read_groups_rejects_a_missing_column(tmp_path, text, word):
    path = tmp_path / "g.csv"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=word):
        tp.read_groups(path)


@pytest.mark.parametrize("text", ["scene,group\n,g\n", "scene,group\ns1,\n"])
def test_read_groups_rejects_an_empty_value(tmp_path, text):
    path = tmp_path / "g.csv"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError):
        tp.read_groups(path)


def test_read_groups_rejects_a_scene_listed_twice(tmp_path):
    path = tmp_path / "g.csv"
    path.write_text("scene,group\ns1,a\ns7,b\ns1,b\n", encoding="utf-8")
    with pytest.raises(ValueError, match="s1"):
        tp.read_groups(path)


# ======== 按组留出：哪些画面进了训练 ======== #


def _four_scenes():
    return [
        _const_scene("a", 10, ALL5),
        _const_scene("b", 20, ALL5[:12]),
        _const_scene("c", 30, ALL5),
        _const_scene("d", 40, ALL5[4:]),
    ]


def test_each_fold_holds_out_a_whole_group(monkeypatch):
    scenes = _four_scenes()
    spy = TrainSpy({"a": 10, "b": 20, "c": 30, "d": 40})
    monkeypatch.setattr(tp, "train", spy)
    # d 不在分组里：它自己是一组，组名就是 d。
    got = tp.leave_groups_out(scenes, groups={"a": "g1", "b": "g1", "c": "g2"}, epochs=1)
    assert [f["group"] for f in got["folds"]] == ["g1", "g2", "d"]
    assert [f["scenes"] for f in got["folds"]] == [["a", "b"], ["c"], ["d"]]
    assert [c["names"] for c in spy.calls] == [{"c", "d"}, {"a", "b", "d"}, {"a", "b", "c"}]


def test_folds_follow_the_first_appearance_of_each_group(monkeypatch):
    scenes = _four_scenes()
    monkeypatch.setattr(tp, "train", TrainSpy())
    got = tp.leave_groups_out(scenes, groups={"a": "zz", "b": "aa", "c": "zz", "d": "aa"}, epochs=1)
    assert [f["group"] for f in got["folds"]] == ["zz", "aa"]
    assert [f["scenes"] for f in got["folds"]] == [["a", "c"], ["b", "d"]]


def test_group_confusions_add_up_per_scene_and_in_total(monkeypatch):
    scenes = _four_scenes()
    monkeypatch.setattr(tp, "train", TrainSpy())
    got = tp.leave_groups_out(scenes, groups={"a": "g1", "b": "g1", "c": "g2"}, epochs=1)
    by_name = {name: classes for name, _, classes in scenes}
    for fold in got["folds"]:
        assert set(fold["per_scene"]) == set(fold["scenes"])
        for name in fold["scenes"]:
            m = np.asarray(fold["per_scene"][name])
            assert m.shape == (5, 5)
            assert m.sum(axis=1).tolist() == np.bincount(by_name[name], minlength=5).tolist()
        summed = sum(np.asarray(fold["per_scene"][n]) for n in fold["scenes"])
        assert np.array_equal(np.asarray(fold["confusion"]), summed)
    assert np.array_equal(np.asarray(got["total"]), sum(np.asarray(f["confusion"]) for f in got["folds"]))
    assert got["counts"] == {name: np.bincount(c, minlength=5).tolist() for name, c in by_name.items()}


def test_fold_confusion_is_the_fold_net_on_the_held_out_scenes(monkeypatch):
    scenes = [_random_scene("a", 1, ALL5), _random_scene("b", 2, ALL5), _random_scene("c", 3, ALL5)]
    monkeypatch.setattr(tp, "train", TrainSpy())
    got = tp.leave_groups_out(scenes, groups={"a": "g", "b": "g"}, epochs=1, keep_nets=True)
    assert set(got["nets"]) == {"g", "c"}
    for fold in got["folds"]:
        held = [s for s in scenes if s[0] in fold["scenes"]]
        assert np.array_equal(np.asarray(fold["confusion"]), _summed(got["nets"][fold["group"]], held))
    assert "nets" not in tp.leave_groups_out(scenes, groups={"a": "g", "b": "g"}, epochs=1)


def test_no_groups_means_one_scene_per_fold(monkeypatch):
    scenes = _four_scenes()
    spy = TrainSpy({"a": 10, "b": 20, "c": 30, "d": 40})
    monkeypatch.setattr(tp, "train", spy)
    got = tp.leave_groups_out(scenes, epochs=1)
    assert [f["group"] for f in got["folds"]] == ["a", "b", "c", "d"]
    assert [f["scenes"] for f in got["folds"]] == [["a"], ["b"], ["c"], ["d"]]
    assert [c["names"] for c in spy.calls] == [{"b", "c", "d"}, {"a", "c", "d"}, {"a", "b", "d"}, {"a", "b", "c"}]


def test_blur_is_passed_to_train(monkeypatch):
    spy = TrainSpy()
    monkeypatch.setattr(tp, "train", spy)
    tp.leave_groups_out(_four_scenes(), groups={"a": "g1", "b": "g1"}, epochs=1, blur=0.7)
    assert spy.calls and all(c["blur"] == 0.7 for c in spy.calls)


def test_a_class_only_in_the_held_out_group_is_flagged():
    patches = np.zeros((40, 32, 32), np.uint8)
    scenes = [
        ("a", patches, np.asarray([FILM] * 20 + [BLUR] * 20, np.int64)),
        ("b", patches, np.asarray([FILM] * 20 + [BLUR] * 20, np.int64)),
        ("c", patches, np.asarray([FILM] * 40, np.int64)),
        ("d", patches, np.asarray([FILM] * 20 + [BLACK] * 20, np.int64)),
    ]
    # “虚的”只在 g 组的两个画面里有：留出 g 时训练集里一个虚的都没有。
    got = tp.leave_groups_out(scenes, groups={"a": "g", "b": "g"}, epochs=1)
    assert [f["no_train"] for f in got["folds"]] == [[BLUR], [], [BLACK]]


# ======== 只留出某些组 ======== #


def test_holdout_only_keeps_other_groups_always_in_training(monkeypatch):
    scenes = _four_scenes() + [_const_scene("e", 50, ALL5)]
    spy = TrainSpy({"a": 10, "b": 20, "c": 30, "d": 40, "e": 50})
    monkeypatch.setattr(tp, "train", spy)
    groups = {"a": "dark_1", "b": "dark_1", "c": "dark_2", "d": "bright"}
    got = tp.leave_groups_out(scenes, groups=groups, holdout_only="dark", epochs=1)
    assert [f["group"] for f in got["folds"]] == ["dark_1", "dark_2"]
    assert [c["names"] for c in spy.calls] == [{"c", "d", "e"}, {"a", "b", "d", "e"}]
    # 合计里只有被留出的画面（a、b、c），不在留出组里的 d、e 不算。
    held = sum(len(s[2]) for s in scenes if s[0] in ("a", "b", "c"))
    assert np.asarray(got["total"]).sum() == held


def test_holdout_only_without_a_matching_group_is_rejected(monkeypatch):
    monkeypatch.setattr(tp, "train", TrainSpy())
    with pytest.raises(ValueError):
        tp.leave_groups_out(_four_scenes(), groups={"a": "dark_1"}, holdout_only="bright", epochs=1)


def test_a_group_entry_for_an_unknown_scene_is_rejected(monkeypatch):
    monkeypatch.setattr(tp, "train", TrainSpy())
    with pytest.raises(ValueError):
        tp.leave_groups_out(_four_scenes(), groups={"a": "g1", "zzz": "g1"}, epochs=1)


def test_fewer_than_two_groups_is_rejected(monkeypatch):
    monkeypatch.setattr(tp, "train", TrainSpy())
    with pytest.raises(ValueError):
        tp.leave_groups_out(_four_scenes(), groups={n: "all" for n in "abcd"}, epochs=1)
    with pytest.raises(ValueError):
        tp.leave_groups_out(_four_scenes()[:1], epochs=1)


def test_an_empty_training_set_is_rejected():
    empty = ("e", np.zeros((0, 32, 32), np.uint8), np.zeros((0,), np.int64))
    # 留出 a 时，剩下的只有一个小块都没有的画面 e。
    with pytest.raises(ValueError):
        tp.leave_groups_out([_const_scene("a", 10, ALL5), empty], epochs=1)


# ======== 旧模型对比和压力测试 ======== #


@pytest.fixture
def three_random_scenes():
    return [_random_scene("a", 1, ALL5), _random_scene("b", 2, ALL5), _random_scene("c", 3, ALL5[:8])]


def test_baseline_is_scored_on_the_same_held_out_patches(monkeypatch, three_random_scenes):
    scenes = three_random_scenes
    monkeypatch.setattr(tp, "train", TrainSpy())
    old = _cheap_net(99)
    got = tp.leave_groups_out(scenes, groups={"a": "g", "b": "g"}, epochs=1, baseline=old)
    for fold in got["folds"]:
        held = [s for s in scenes if s[0] in fold["scenes"]]
        assert np.array_equal(np.asarray(fold["baseline"]), _summed(old, held))
    assert np.array_equal(np.asarray(got["total_baseline"]), sum(np.asarray(f["baseline"]) for f in got["folds"]))
    plain = tp.leave_groups_out(scenes, groups={"a": "g", "b": "g"}, epochs=1)
    assert "total_baseline" not in plain and all("baseline" not in f for f in plain["folds"])


def test_stress_scores_the_fold_net_on_perturbed_patches(monkeypatch, three_random_scenes):
    scenes = three_random_scenes
    monkeypatch.setattr(tp, "train", TrainSpy())
    got = tp.leave_groups_out(scenes, groups={"b": "g", "c": "g"}, epochs=1, stress=True, keep_nets=True)
    for fold in got["folds"]:
        assert set(fold["stress"]) == set(KINDS)
        held = [s for s in scenes if s[0] in fold["scenes"]]
        for kind in KINDS:
            want = _summed(got["nets"][fold["group"]], held, kind)
            assert np.array_equal(np.asarray(fold["stress"][kind]), want), kind
    assert set(got["total_stress"]) == set(KINDS)
    for kind in KINDS:
        want = sum(np.asarray(f["stress"][kind]) for f in got["folds"])
        assert np.array_equal(np.asarray(got["total_stress"][kind]), want)
    plain = tp.leave_groups_out(scenes, groups={"b": "g", "c": "g"}, epochs=1)
    assert "total_stress" not in plain and all("stress" not in f for f in plain["folds"])


def test_leave_one_scene_out_is_unchanged(three_random_scenes):
    got = tp.leave_one_scene_out(three_random_scenes, epochs=1, seed=0)
    assert [f["scene"] for f in got["folds"]] == ["a", "b", "c"]
    assert set(got) == {"folds", "counts", "total"}
    assert all(set(f) == {"scene", "confusion", "no_train"} for f in got["folds"])


# ======== 扰动 ======== #


def test_perturb_matches_opencv_blur_and_dimming():
    rng = np.random.default_rng(5)
    patches = rng.integers(0, 256, (6, 32, 32), dtype=np.uint8)
    keep = patches.copy()
    for kind, sigma in (("blur0.5", 0.5), ("blur1.0", 1.0)):
        got = tp.perturb(patches, kind)
        assert got.dtype == np.uint8 and got.shape == patches.shape
        for p, g in zip(patches, got):
            blurred = cv2.GaussianBlur(p.astype(np.float32), (0, 0), sigma, borderType=cv2.BORDER_REPLICATE)
            assert np.array_equal(g, np.clip(np.rint(blurred), 0, 255).astype(np.uint8))
    got = tp.perturb(patches, "dim0.8")
    assert got.dtype == np.uint8
    assert np.array_equal(got, np.clip(np.rint(patches * 0.8), 0, 255).astype(np.uint8))
    # 输入不能被改动。
    assert np.array_equal(patches, keep)


def test_perturb_rejects_an_unknown_kind():
    with pytest.raises(ValueError):
        tp.perturb(np.zeros((2, 32, 32), np.uint8), "blur2.0")


# ======== 训练时的随机模糊 ======== #


def _checker(n=32, cell=4):
    yy, xx = np.mgrid[:n, :n]
    return (((yy // cell + xx // cell) % 2) * 200 + 20).astype(np.float32)


@pytest.mark.parametrize("image", ["checker", "random"])
def test_blur_batch_matches_opencv_with_one_radius(image):
    img = _checker() if image == "checker" else np.random.default_rng(1).uniform(0, 255, (32, 40)).astype(np.float32)
    sigmas = torch.tensor([0.0, 0.5, 1.0])
    x = torch.from_numpy(np.stack([img, img, img]))
    got = tp.blur_batch(x, sigmas)
    assert isinstance(got, torch.Tensor) and got.shape == x.shape
    # σ 为 0 的一行原样返回。
    assert torch.equal(got[0], x[0])
    # 整批用同一个半径 R = max(1, ceil(4·最大的 σ)) = 4。
    r = 4
    for i, sigma in ((1, 0.5), (2, 1.0)):
        want = cv2.GaussianBlur(img, (2 * r + 1, 2 * r + 1), sigma, borderType=cv2.BORDER_REPLICATE)
        assert np.abs(got[i].numpy() - want).max() < 1e-3, sigma


def test_blur_batch_with_all_sigmas_zero_changes_nothing():
    x = torch.from_numpy(np.stack([_checker(), _checker()[::-1].copy()]))
    assert torch.equal(tp.blur_batch(x, torch.zeros(2)), x)


def test_blur_sigmas_only_for_film_and_lit():
    y = torch.tensor([c for c in range(5) for _ in range(200)], dtype=torch.int64)
    sigmas = tp.blur_sigmas(y, 1.0, torch.Generator().manual_seed(0))
    assert sigmas.shape == (len(y),)
    soft = (y == FILM) | (y == LIT)
    assert (sigmas[soft] >= 0).all() and (sigmas[soft] <= 1.0).all()
    assert (sigmas[y == FILM] > 0).any() and (sigmas[y == LIT] > 0).any()
    assert torch.equal(sigmas[~soft], torch.zeros(int((~soft).sum())))
    none = tp.blur_sigmas(y, 0.0, torch.Generator().manual_seed(0))
    assert torch.equal(none, torch.zeros(len(y)))


def _same_weights(a, b):
    return all(torch.equal(pa, pb) for pa, pb in zip(a.parameters(), b.parameters()))


def test_train_with_blur_is_reproducible_and_blur_zero_is_the_old_training():
    rng = np.random.default_rng(3)
    classes = np.asarray([c for c in range(5) for _ in range(16)], np.int64)
    patches = rng.integers(0, 256, (len(classes), 32, 32), dtype=np.uint8)
    old = tp.train(patches, classes, epochs=1, seed=4)
    zero = tp.train(patches, classes, epochs=1, seed=4, blur=0.0)
    assert _same_weights(old, zero)
    one = tp.train(patches, classes, epochs=1, seed=4, blur=1.0)
    again = tp.train(patches, classes, epochs=1, seed=4, blur=1.0)
    assert _same_weights(one, again)
    assert not _same_weights(one, zero)


# ======== 通过的条件：照亮的料层，和旧模型比 ======== #


def _matrix(film_layer=0, blur_layer=0, white_layer=0, lit_ok=90, lit_black=5, film=True, blur=True, lit=True, white=True):
    """每一类 100 个样本的混淆矩阵，参数是被认错的个数（也就是百分点）。"""
    m = np.zeros((5, 5), np.int64)
    if film:
        m[FILM] = [100 - film_layer, film_layer, 0, 0, 0]
    if lit:
        m[LIT] = [100 - lit_ok - lit_black, lit_ok, lit_black, 0, 0]
    m[BLACK] = [0, 0, 100, 0, 0]
    if blur:
        m[BLUR] = [0, 0, blur_layer, 100 - blur_layer, 0]
    if white:
        m[WHITE] = [0, white_layer, 0, 0, 100 - white_layer]
    return m


def test_gates_report_lit_recall():
    g = tp.gates(_matrix(lit_ok=80, lit_black=15))
    assert g["lit_as_lit"] == pytest.approx(0.80)
    assert g["lit_as_layer"] == pytest.approx(0.95)
    for key in ("film_as_layer", "layer_as_film", "blur_as_film", "blur_as_layer", "white_as_layer", "passed"):
        assert key in g
    g = tp.gates(_matrix(lit=False))
    assert g["lit_as_lit"] is None and g["lit_as_layer"] is None


def _passes(new, old):
    got = tp.compare(new, old)
    assert isinstance(got["passed"], bool) and isinstance(got["reasons"], list)
    assert all(isinstance(r, str) for r in got["reasons"])
    if got["passed"]:
        assert got["reasons"] == []
    else:
        assert got["reasons"]
    return got["passed"]


def test_compare_passes_when_nothing_got_worse():
    assert _passes(_matrix(), _matrix())
    assert _passes(_matrix(film_layer=1, lit_ok=92), _matrix(film_layer=3, lit_ok=90))
    assert _passes(_matrix().tolist(), _matrix().tolist())


@pytest.mark.parametrize("key", ["film_layer", "blur_layer", "white_layer"])
def test_compare_fails_over_five_percent(key):
    # 旧模型也是 6%：没有变坏，但超过 5% 仍然不通过。
    assert not _passes(_matrix(**{key: 6}), _matrix(**{key: 6}))
    assert _passes(_matrix(**{key: 5}), _matrix(**{key: 5}))


@pytest.mark.parametrize("key", ["film_layer", "blur_layer", "white_layer"])
def test_compare_fails_when_worse_than_old_by_more_than_one_point(key):
    assert not _passes(_matrix(**{key: 4}), _matrix(**{key: 2}))
    assert not _passes(_matrix(**{key: 2}), _matrix(**{key: 0}))


@pytest.mark.parametrize("key", ["film_layer", "blur_layer", "white_layer"])
@pytest.mark.parametrize("old", [0, 1, 2, 3, 4])
def test_compare_allows_exactly_one_point_worse(key, old):
    assert _passes(_matrix(**{key: old + 1}), _matrix(**{key: old}))


def test_compare_fails_when_lit_recall_drops():
    assert not _passes(_matrix(lit_ok=89, lit_black=6), _matrix(lit_ok=90, lit_black=5))
    assert _passes(_matrix(lit_ok=90, lit_black=5), _matrix(lit_ok=90, lit_black=5))


def test_compare_with_missing_classes():
    # 新矩阵没有白：白那一项不算。
    assert _passes(_matrix(white=False), _matrix(white_layer=0))
    # 新矩阵没有照亮的料层：认出率那一项不算；旧矩阵没有时也不比。
    assert _passes(_matrix(lit=False), _matrix(lit_ok=95, lit_black=0))
    assert _passes(_matrix(lit_ok=50, lit_black=0), _matrix(lit=False))
    # 新矩阵没有膜或没有虚的：不通过。
    assert not _passes(_matrix(film=False), _matrix())
    assert not _passes(_matrix(blur=False), _matrix())


# ======== 报告 ======== #


def _group_result(baseline=None, stress=False):
    scenes = [_random_scene("scene_a1", 1, ALL5), _random_scene("scene_a2", 2, ALL5), _random_scene("scene_b", 3, ALL5)]
    groups = {"scene_a1": "grp_A", "scene_a2": "grp_A", "scene_b": "grp_B"}
    return tp.leave_groups_out(scenes, groups=groups, epochs=1, baseline=baseline, stress=stress)


def test_report_names_groups_and_their_scenes():
    text = tp.report_text(_group_result(), ["合成，按组留出"])
    for word in ("合成，按组留出", "grp_A", "grp_B", "scene_a1", "scene_a2", "scene_b"):
        assert word in text
    assert "旧模型" not in text and "只报不设线" not in text


def test_report_has_old_model_and_stress_sections():
    text = tp.report_text(_group_result(baseline=_cheap_net(7), stress=True), [])
    assert "旧模型" in text and "照亮的料层认出率" in text
    assert "只报不设线" in text
    for kind in KINDS:
        assert kind in text


# ======== 命令行 ======== #


def _write_scene(folder_notes, folder_pictures, name, scene):
    img, labels = render_both(scene)
    cv2.imencode(".png", img)[1].tofile(str(folder_pictures / f"{name}.png"))
    regions = []
    # 把类别图里每一类的最大连通块的外接矩形向里缩一点，当成一个多边形（只为了造一个合法的标注文件）。
    for c, label in enumerate(rg.CLASSES):
        mask = (labels == c).astype(np.uint8)
        n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        if n < 2:
            continue
        x, y, w, h, _ = stats[1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))]
        # 只取确实整块都是这一类的矩形，否则跳过。
        x0, y0, x1, y1 = x + w // 4, y + h // 4, x + 3 * w // 4, y + 3 * h // 4
        if (labels[y0:y1, x0:x1] == c).mean() < 0.99 or min(x1 - x0, y1 - y0) < 48:
            continue
        regions.append({"label": label, "polygon": [[int(x0), int(y0)], [int(x1), int(y0)], [int(x1), int(y1)], [int(x0), int(y1)]]})
    data = {"image": f"{name}.png", "by": "first", "regions": regions}
    (folder_notes / f"{name}.json").write_text(json.dumps(data), encoding="utf-8")


@pytest.fixture(scope="module")
def folders(tmp_path_factory):
    """三个合成画面 s1、s2、s3，只渲染一次。"""
    root = tmp_path_factory.mktemp("组")
    notes, pictures = root / "标注", root / "图片"
    notes.mkdir(), pictures.mkdir()
    _write_scene(notes, pictures, "s1", Scene(seed=1))
    _write_scene(notes, pictures, "s2", Scene(seed=2, corner=(1170.0, 640.0)))
    _write_scene(notes, pictures, "s3", Scene(band_left=80, band_top=60, layer="dark", seed=3))
    return notes, pictures


@pytest.fixture(scope="module")
def sizes(folders):
    """每个画面取到的小块数（和命令行用同样的 --per-class 30、种子 0）。"""
    return {name: len(classes) for name, _, classes in tp.load_scenes(folders[0], folders[1], 30, 0)}


def _groups_file(tmp_path, text, encoding="utf-8-sig"):
    path = tmp_path / "分组.csv"
    path.write_text(text, encoding=encoding)
    return path


def _baseline_file(tmp_path):
    path = tmp_path / "old.pt"
    torch.save(_cheap_net(3).state_dict(), path)
    return path


class RealTrainSpy:
    """记下每次训练的小块数和 blur，再真的训练（命令行里给的轮数）。"""

    def __init__(self, original):
        self.original = original
        self.calls = []

    def __call__(self, patches, classes, epochs=30, seed=0, device="cpu", blur=0.0):
        self.calls.append({"n": len(patches), "blur": blur})
        return self.original(patches, classes, epochs=epochs, seed=seed, device=device, blur=blur)


def _run(folders, out, *extra):
    notes, pictures = folders
    return tp.main([str(notes), str(pictures), "--out", str(out), "--epochs", "1", "--per-class", "30", *map(str, extra)])


def _report(out):
    raw = (out / "report.txt").read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf")
    return raw.decode("utf-8-sig")


def test_cli_groups_writes_one_fold_model_per_group(folders, sizes, tmp_path, monkeypatch):
    spy = RealTrainSpy(tp.train)
    monkeypatch.setattr(tp, "train", spy)
    groups = _groups_file(tmp_path, "scene,group\ns1,dark_a\ns2,dark_a\n")
    out = tmp_path / "输出"
    assert _run(folders, out, "--groups", groups, "--fold-models") == 0
    assert sorted(p.name for p in out.glob("fold_*.pt")) == ["fold_dark_a.pt", "fold_s3.pt"]
    net = tp.build_net()
    net.load_state_dict(torch.load(out / "film.pt", weights_only=True))
    # 两折（留出 dark_a、留出 s3），再加上用全部画面训练的 film.pt。
    everything = sum(sizes.values())
    assert sorted(c["n"] for c in spy.calls) == sorted([sizes["s3"], sizes["s1"] + sizes["s2"], everything])
    text = _report(out)
    assert "dark_a" in text and "s1" in text and "s2" in text and "s3" in text


def test_cli_holdout_only(folders, tmp_path):
    groups = _groups_file(tmp_path, "scene,group\ns1,dark_a\ns2,bright\n")
    out = tmp_path / "o"
    assert _run(folders, out, "--groups", groups, "--holdout-only", "dark", "--fold-models") == 0
    assert sorted(p.name for p in out.glob("fold_*.pt")) == ["fold_dark_a.pt"]
    assert (out / "film.pt").is_file()
    assert "dark_a" in _report(out)


def test_cli_holdout_only_matching_no_group_is_an_error(folders, tmp_path, capsys):
    groups = _groups_file(tmp_path, "scene,group\ns1,dark_a\n")
    assert _run(folders, tmp_path / "o", "--groups", groups, "--holdout-only", "nothing") == 2
    assert capsys.readouterr().err.strip()


def test_cli_groups_file_with_a_scene_without_notes_is_an_error(folders, tmp_path, capsys):
    groups = _groups_file(tmp_path, "scene,group\ns1,dark_a\ns9,dark_a\n")
    assert _run(folders, tmp_path / "o", "--groups", groups) == 2
    assert capsys.readouterr().err.strip()


def test_cli_blur_is_accepted_and_used(folders, tmp_path, monkeypatch):
    spy = RealTrainSpy(tp.train)
    monkeypatch.setattr(tp, "train", spy)
    groups = _groups_file(tmp_path, "scene,group\ns1,dark_a\ns2,dark_a\n")
    out = tmp_path / "o"
    # 按组留出时，每一折和最后的 film.pt 都要用同样的 blur 训练。
    assert _run(folders, out, "--groups", groups, "--blur", "1.0") == 0
    assert (out / "film.pt").is_file()
    assert len(spy.calls) == 3
    assert spy.calls and all(c["blur"] == 1.0 for c in spy.calls)


def test_cli_stress_and_baseline_sections(folders, tmp_path):
    groups = _groups_file(tmp_path, "scene,group\ns1,dark_a\ns2,dark_a\n")
    out = tmp_path / "o"
    assert _run(folders, out, "--groups", groups, "--stress", "--baseline", _baseline_file(tmp_path)) == 0
    text = _report(out)
    assert "只报不设线" in text and "旧模型" in text and "照亮的料层认出率" in text
    for kind in KINDS:
        assert kind in text


@pytest.mark.parametrize("problem", ["missing", "garbage", "wrong_shape"])
def test_cli_bad_baseline_is_an_error(folders, tmp_path, capsys, problem):
    groups = _groups_file(tmp_path, "scene,group\ns1,dark_a\n")
    path = tmp_path / "old.pt"
    if problem == "garbage":
        path.write_bytes(b"this is not a model")
    elif problem == "wrong_shape":
        torch.save({"0.weight": torch.zeros(3)}, path)
    assert _run(folders, tmp_path / "o", "--groups", groups, "--baseline", path) == 2
    assert capsys.readouterr().err.strip()


def test_cli_exclude_trains_one_model_without_those_groups(folders, sizes, tmp_path, monkeypatch):
    spy = RealTrainSpy(tp.train)
    monkeypatch.setattr(tp, "train", spy)
    groups = _groups_file(tmp_path, "scene,group\ns1,dark_a\ns2,dark_a\n")
    out = tmp_path / "o"
    assert _run(folders, out, "--groups", groups, "--exclude", "dark_a") == 0
    # 不做验证：只训练一次，用的只有 s3。
    assert [c["n"] for c in spy.calls] == [sizes["s3"]]
    assert (out / "film.pt").is_file()
    assert not list(out.glob("fold_*.pt"))
    text = _report(out)
    assert "dark_a" in text and "s3" in text


def test_cli_exclude_two_groups(folders, sizes, tmp_path, monkeypatch):
    spy = RealTrainSpy(tp.train)
    monkeypatch.setattr(tp, "train", spy)
    groups = _groups_file(tmp_path, "scene,group\ns1,g1\ns2,g2\ns3,g3\n", encoding="utf-8")
    assert _run(folders, tmp_path / "o", "--groups", groups, "--exclude", "g1,g3") == 0
    assert [c["n"] for c in spy.calls] == [sizes["s2"]]


def test_cli_exclude_unknown_group_is_an_error(folders, tmp_path, capsys):
    groups = _groups_file(tmp_path, "scene,group\ns1,dark_a\n")
    assert _run(folders, tmp_path / "o", "--groups", groups, "--exclude", "dark_a,nosuch") == 2
    assert "nosuch" in capsys.readouterr().err


def test_cli_exclude_needs_groups(folders, tmp_path, capsys):
    assert _run(folders, tmp_path / "o", "--exclude", "s1") == 2
    assert capsys.readouterr().err.strip()


@pytest.mark.parametrize("extra", ["holdout", "baseline", "stress"])
def test_cli_exclude_does_not_combine_with_validation_options(folders, tmp_path, capsys, extra):
    groups = _groups_file(tmp_path, "scene,group\ns1,dark_a\ns2,dark_b\n")
    more = {
        "holdout": ["--holdout-only", "dark"],
        "baseline": ["--baseline", _baseline_file(tmp_path)],
        "stress": ["--stress"],
    }[extra]
    assert _run(folders, tmp_path / "o", "--groups", groups, "--exclude", "dark_a", *more) == 2
    assert capsys.readouterr().err.strip()


def test_train_blurs_only_film_and_lit_rows_before_brightness_and_noise(monkeypatch):
    # 小块的灰度代表类别：模糊的那些行必须全是 film、lit，而且 film、lit 的每一行都送去模糊过（σ 可以是 0）。
    classes = np.asarray([c for c in range(5) for _ in range(40)], np.int64)
    patches = np.stack([np.full((32, 32), 30 * c + 10, np.uint8) for c in classes])
    seen = []
    real = tp.blur_batch

    def spy(x, sigmas):
        seen.append((x.clone(), torch.as_tensor(sigmas).clone()))
        return real(x, sigmas)

    monkeypatch.setattr(tp, "blur_batch", spy)
    tp.train(patches, classes, epochs=1, seed=0, blur=1.0)
    assert seen
    for x, sigmas in seen:
        values = x[:, 0, 0]
        # 还没加亮度和噪声：灰度是原样的整数值
        assert set(values.tolist()) <= {30.0 * c + 10 for c in range(5)}
        film_or_lit = (values == 10) | (values == 40)
        assert bool((sigmas[~film_or_lit] == 0).all())
        assert bool((sigmas[film_or_lit] > 0).any())


def _result_with(total, base):
    fold = {"group": "g", "scenes": ["a", "b"], "confusion": total.tolist(), "per_scene": {"a": total.tolist(), "b": total.tolist()},
            "no_train": [], "baseline": base.tolist()}
    return {"folds": [fold], "counts": {"a": [100] * 5, "b": [100] * 5}, "total": total.tolist(), "total_baseline": base.tolist()}


def _squash(text):
    return " ".join(text.split())


def test_report_puts_new_and_old_numbers_in_the_right_columns():
    new = _matrix(film_layer=4, blur_layer=3, white_layer=1, lit_ok=70)
    old = _matrix(film_layer=2, blur_layer=1, white_layer=0, lit_ok=90)
    text = _squash(tp.report_text(_result_with(new, old)))
    assert "膜被认成料层或黑 4.0% 2.0% 朝 OK 错" in text
    assert "虚的被认成料层或黑 3.0% 1.0% 朝 OK 错" in text
    assert "白被认成料层或黑 1.0% 0.0% 朝 OK 错" in text
    assert "照亮的料层认出率（认成 lit） 70.0% 90.0%" in text
    assert "*** 没有过 ***" in text
    assert "这一折和旧模型比：没有过" in text
    assert "膜→料层或黑 4.0%，虚的→料层或黑 3.0%，白→料层或黑 1.0%" in text
    assert "膜被认成料层或黑：4.0%" in text and "虚的被认成料层或黑：3.0%" in text
    # 反过来（新的更好）就是过了
    text = _squash(tp.report_text(_result_with(old, new)))
    assert "结论：过了" in text and "这一折和旧模型比：过了" in text


def test_group_name_equal_to_an_ungrouped_scene_is_rejected():
    scenes = [_const_scene("a", 10, ALL5), _const_scene("b", 20, ALL5), _const_scene("g", 30, ALL5)]
    with pytest.raises(ValueError, match="g"):
        tp.leave_groups_out(scenes, groups={"a": "g", "b": "g"}, epochs=1)


def test_holdout_only_matches_the_start_of_the_name(monkeypatch):
    monkeypatch.setattr(tp, "train", TrainSpy())
    scenes = [_const_scene("a", 10, ALL5), _const_scene("b", 20, ALL5), _const_scene("c", 30, ALL5)]
    got = tp.leave_groups_out(scenes, groups={"a": "x_dark", "b": "dark_1", "c": "dark_2"}, holdout_only="dark", epochs=1)
    assert [f["group"] for f in got["folds"]] == ["dark_1", "dark_2"]


@pytest.mark.parametrize("bad", ["a/b", "a\\b", "a:b", "a*b", 'a"b', "a?b", "a<b", "a>b", "a|b"])
def test_read_groups_rejects_group_names_that_cannot_be_file_names(tmp_path, bad):
    path = tmp_path / "g.csv"
    path.write_text(f"scene,group\ns1,{bad}\n", encoding="utf-8")
    with pytest.raises(ValueError):
        tp.read_groups(path)


def test_cli_without_groups_says_by_scene(folders, tmp_path):
    out = tmp_path / "o"
    assert _run(folders, out) == 0
    text = _report(out)
    assert "按画面留出的验证" in text and "按组留出" not in text


def test_cli_with_groups_says_by_group_and_lists_ungrouped_scenes(folders, tmp_path):
    groups = _groups_file(tmp_path, "scene,group\ns1,dark_a\ns2,dark_a\n")
    out = tmp_path / "o"
    assert _run(folders, out, "--groups", groups) == 0
    text = _report(out)
    assert "按组留出" in text
    assert "没写进分组" in text and "s3" in text.split("没写进分组")[1].splitlines()[0]


@pytest.mark.parametrize("option", ["--groups", "--baseline", "--holdout-only", "--exclude"])
def test_cli_empty_option_values_are_errors(folders, tmp_path, capsys, option):
    assert _run(folders, tmp_path / "o", option, "") == 2
    assert capsys.readouterr().err.strip()


def test_cli_exclude_with_fold_models_is_an_error(folders, tmp_path, capsys):
    groups = _groups_file(tmp_path, "scene,group\ns1,dark_a\ns2,dark_b\n")
    assert _run(folders, tmp_path / "o", "--groups", groups, "--exclude", "dark_a", "--fold-models") == 2
    assert capsys.readouterr().err.strip()


@pytest.mark.parametrize("value", ["nan", "inf", "-1"])
def test_cli_blur_must_be_a_finite_non_negative_number(folders, tmp_path, capsys, value):
    assert _run(folders, tmp_path / "o", "--blur", value) == 2
    assert capsys.readouterr().err.strip()


def test_cli_baseline_section_is_there(folders, tmp_path):
    groups = _groups_file(tmp_path, "scene,group\ns1,dark_a\ns2,dark_a\n")
    out = tmp_path / "o"
    assert _run(folders, out, "--groups", groups, "--baseline", _baseline_file(tmp_path)) == 0
    assert "【和旧模型比】" in _report(out)


def test_cli_exclude_report_lists_only_the_scenes_used(folders, tmp_path):
    groups = _groups_file(tmp_path, "scene,group\ns1,dark_a\ns2,dark_a\n")
    out = tmp_path / "o"
    assert _run(folders, out, "--groups", groups, "--exclude", "dark_a") == 0
    used = [line for line in _report(out).splitlines() if line.startswith("用来训练的画面")]
    assert used == ["用来训练的画面：s3"]
