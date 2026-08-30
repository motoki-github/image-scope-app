"""ディレクトリ走査・キャッシュ・先読みのテスト（仕様書 §2.1 / §2.2）。"""

from __future__ import annotations

from PIL import Image

from imgscope.navigator import ImageCache, ImageNavigator, list_images, natural_sort_key


def _make_images(directory, names):
    for name in names:
        Image.new("RGB", (32, 24), (10, 20, 30)).save(directory / name)


class TestNaturalSort:
    def test_数値部分を数として比べる(self):
        names = ["img10.png", "img2.png", "img1.png"]
        assert sorted(names, key=natural_sort_key) == ["img1.png", "img2.png", "img10.png"]

    def test_大文字小文字を区別しない(self):
        names = ["b.png", "A.png"]
        assert sorted(names, key=natural_sort_key) == ["A.png", "b.png"]

    def test_ゼロ埋めと混在しても破綻しない(self):
        names = ["a9.png", "a10.png", "a09.png"]
        result = sorted(names, key=natural_sort_key)
        assert result.index("a10.png") == 2


class TestListImages:
    def test_対応形式だけを拾う(self, tmp_path):
        _make_images(tmp_path, ["a.png", "b.jpg", "c.bmp", "d.tif", "e.webp"])
        (tmp_path / "readme.txt").write_text("x")
        assert len(list_images(tmp_path)) == 5

    def test_隠しファイルを除外する(self, tmp_path):
        _make_images(tmp_path, ["a.png"])
        Image.new("RGB", (4, 4)).save(tmp_path / "._resource.png")
        assert [p.name for p in list_images(tmp_path)] == ["a.png"]

    def test_サブフォルダは再帰しない(self, tmp_path):
        _make_images(tmp_path, ["a.png"])
        sub = tmp_path / "sub"
        sub.mkdir()
        _make_images(sub, ["b.png"])
        assert [p.name for p in list_images(tmp_path)] == ["a.png"]

    def test_存在しないフォルダなら空(self, tmp_path):
        assert list_images(tmp_path / "nope") == []


class TestNavigator:
    def test_フォルダを開くと先頭が選ばれる(self, tmp_path):
        _make_images(tmp_path, ["a.png", "b.png", "c.png"])
        nav = ImageNavigator()
        assert nav.open_path(tmp_path)
        assert nav.position_text() == "1 / 3"
        nav.shutdown()

    def test_ファイルを開くと親フォルダが一覧化されそのファイルが選ばれる(self, tmp_path):
        _make_images(tmp_path, ["a.png", "b.png", "c.png"])
        nav = ImageNavigator()
        nav.open_path(tmp_path / "b.png")
        assert nav.position_text() == "2 / 3"
        assert nav.current_path.name == "b.png"
        nav.shutdown()

    def test_前後に移動できる(self, tmp_path):
        _make_images(tmp_path, ["a.png", "b.png", "c.png"])
        nav = ImageNavigator()
        nav.open_path(tmp_path)
        assert nav.move(1) and nav.current_path.name == "b.png"
        assert nav.move(-1) and nav.current_path.name == "a.png"
        nav.shutdown()

    def test_端ではループしない(self, tmp_path):
        _make_images(tmp_path, ["a.png", "b.png"])
        nav = ImageNavigator()
        nav.open_path(tmp_path)
        assert not nav.can_move(-1)
        assert not nav.move(-1)
        nav.goto(1)
        assert not nav.can_move(1)
        assert not nav.move(1)
        nav.shutdown()

    def test_読み込めないファイルは一覧に残りエラーを返す(self, tmp_path):
        _make_images(tmp_path, ["a.png", "c.png"])
        (tmp_path / "b.png").write_bytes(b"broken")
        nav = ImageNavigator()
        nav.open_path(tmp_path)
        assert nav.count == 3  # 黙って消さない
        nav.goto(1)
        image, error = nav.load_current()
        assert image is None and error
        nav.shutdown()

    def test_先読みフックが呼ばれる(self, tmp_path):
        """ヒストグラムのような重い前計算を先読みスレッドで温められること（§2.7）。"""
        _make_images(tmp_path, [f"img{i}.png" for i in range(1, 5)])
        warmed = []
        nav = ImageNavigator(prefetch_radius=2, prefetch_hook=lambda img: warmed.append(img.path))
        nav.open_path(tmp_path)
        nav.prefetch()
        nav.wait_for_prefetch()
        assert warmed  # 先読みした画像に対して呼ばれている
        assert all(p in nav.files for p in warmed)
        nav.shutdown()

    def test_先読みフックが失敗しても先読みは壊れない(self, tmp_path):
        def boom(_image):
            raise RuntimeError("フックの失敗")

        _make_images(tmp_path, ["a.png", "b.png", "c.png"])
        nav = ImageNavigator(prefetch_hook=boom)
        nav.open_path(tmp_path)
        nav.prefetch()
        nav.wait_for_prefetch()
        assert nav.is_cached(nav.files[1])  # キャッシュは正常に積まれている
        nav.shutdown()

    def test_先読みでキャッシュに乗る(self, tmp_path):
        _make_images(tmp_path, [f"img{i}.png" for i in range(1, 6)])
        nav = ImageNavigator(prefetch_radius=2)
        nav.open_path(tmp_path)
        nav.load_current()
        nav.prefetch()
        nav.wait_for_prefetch()
        assert nav.is_cached(nav.files[1])
        nav.shutdown()


class TestImageCache:
    def test_枚数上限で古いものから捨てる(self, tmp_path):
        _make_images(tmp_path, [f"img{i}.png" for i in range(1, 6)])
        from imgscope.image_model import load_image

        cache = ImageCache(max_items=3)
        paths = sorted(tmp_path.glob("*.png"))
        for path in paths:
            cache.put(path, load_image(path))
        assert len(cache) == 3
        assert paths[0] not in cache
        assert paths[-1] in cache

    def test_メモリ予算を超えたら捨てる(self, tmp_path):
        from imgscope.image_model import load_image

        for i in range(4):
            Image.new("RGB", (400, 400)).save(tmp_path / f"big{i}.png")
        # 1枚 = 400*400*3 = 480KB。予算を1MBにすれば2枚程度しか乗らない
        cache = ImageCache(max_items=10, budget_bytes=1_000_000)
        for path in sorted(tmp_path.glob("*.png")):
            cache.put(path, load_image(path))
        assert len(cache) <= 3
        assert cache.total_bytes() <= 1_500_000

    def test_参照したものは新しく扱われる(self, tmp_path):
        from imgscope.image_model import load_image

        _make_images(tmp_path, ["a.png", "b.png", "c.png"])
        paths = sorted(tmp_path.glob("*.png"))
        cache = ImageCache(max_items=2)
        cache.put(paths[0], load_image(paths[0]))
        cache.put(paths[1], load_image(paths[1]))
        cache.get(paths[0])  # a を触る
        cache.put(paths[2], load_image(paths[2]))
        assert paths[0] in cache  # 触った a は残る
        assert paths[1] not in cache
