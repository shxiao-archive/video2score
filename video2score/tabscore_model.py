"""合谱用的数据结构和常量：调弦、时值单位、音符/小节/全曲标记，以及几处共用的小工具（音名、拍号、整小节休止、各小节调号）。

tabscore 的其他子模块都从这里取；由 tabscore 再导出。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from video2score.tab import FretNote


# 空弦音高（MIDI），第 1 弦（最细、音最高）在前。
TUNINGS = {
    4: (43, 38, 33, 28),  # 贝斯 G D A E
    5: (43, 38, 33, 28, 23),  # 五弦贝斯 G D A E B
    6: (64, 59, 55, 50, 45, 40),  # 吉他 E B G D A E
    7: (64, 59, 55, 50, 45, 40, 35),
}
# 六弦贝斯 C G D A E B：和六弦吉他一样是 6 条线，只能靠用户选的乐器分开。
BASS_6 = (48, 43, 38, 33, 28, 23)
# 一个四分音符分成 480 份：三连音、五连音、六十四分音符都能用整数表示。
DIVISIONS = 480
_STEPS = ("C", "C", "D", "D", "E", "F", "F", "G", "G", "A", "A", "B")
_ALTERS = (0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0)


@dataclass
class ScoreNote:
    duration: Fraction
    rest: bool = False
    frets: list[FretNote] = field(default_factory=list)
    dots: int = 0
    kind: str = "quarter"
    tie_from_previous: bool = False
    tie_to_next: bool = False
    # 连音：实际时值和正常时值之比（三连音是 2/3），以及括号的头尾。
    tuplet: Fraction | None = None
    tuplet_mark: str | None = None
    # 五线谱上符头的高度（从第一线往下数几个线距）。延音前后两个音高度一样。
    staff_y: float | None = None
    # 演奏技巧：slide-start / slide-stop（两音之间的滑音）、scoop（从下滑入）、plop（从上滑入）、
    # doit（向上滑出）、falloff（向下滑出）、hammer、pull、staccato。
    marks: set[str] = field(default_factory=set)
    # 装饰音：不占时值，写在后面那个音前面。
    grace: bool = False
    # 五线谱上的符干方向（"up" / "down"，不知道是 None）和与后一个音之间有没有符杠（不知道是 None）。
    stem: str | None = None
    beam_next: bool | None = None
    # 五线谱上有音、TAB 上没数字、又接不上前一个音的延音：先用休止占位（多认的符头常是这种）。
    placeholder: bool = False
    # 小节图里的横坐标；两音之间那道斜线归谁（"out" 前一个音滑出、"in" 后一个音滑入，按五线谱上斜笔的高度定）。
    x: float | None = None
    slide_owner: str | None = None
    # 和前一个音之间，五线谱上有没有延音弧线（同一小节里才看；看不了是 None）。
    tie_arc: bool | None = None
    # 闷音的 X 左边印着临时升降号。
    altered: bool = False


@dataclass
class ScoreMeasure:
    number: int | None
    notes: list[ScoreNote]
    meter: Fraction
    strings: int
    rests_after: int = 0
    issues: list[str] = field(default_factory=list)
    # 小节开头印着拍号：读出来的拍号；印了但没读出来时 signature 是 None、new_meter 为真。
    signature: Fraction | None = None
    new_meter: bool = False
    # 小节开头印着调号时读出的升降号数（升为正）；没印或没读出是 None，沿用前面的调号。
    fifths: int | None = None
    # 这一格里的推弦箭头：(横坐标, 半音数, TAB 线距)。归哪个音要看前面的小节，由 _link_bends 定。
    bends: list = field(default_factory=list)
    # 这一格第一次出现在画面上的时间（秒）和出现的帧数，估速度用。
    seconds: float | None = None
    seen: int = 0
    # 小节库里这一格的干净图（相对作业目录），界面上列有问题的小节时显示。
    image: str | None = None
    # 同一格的原图（截下来没清洗的），核对时和干净图对照。
    raw: str | None = None
    # 反复记号（和 reference.RefMeasure 一样）：左边是正向反复线；右边是反向反复线时这一段一共演几遍（0 是没有）。
    repeat_start: bool = False
    repeat_times: int = 0


@dataclass
class Marks:
    """全曲的谱面记号：调弦（第 1 弦在前的 MIDI 音高）、调号（升号数为正）、速度（每分钟四分音符数）。读不出的是 None。"""

    tuning: tuple[int, ...] | None = None
    key: int | None = None
    tempo: int | None = None
    # 速度是按视频时间估出来的（画面里没印速度）。
    tempo_estimated: bool = False
    # 用户选的乐器：True 贝斯、False 吉他、None 没选（按调弦猜）。
    bass: bool | None = None
    # 调号是数竖笔估的（前缀图里没有谱号）：第一小节按调号位置规则认出来的更可信，read_job 会换掉它。
    key_guessed: bool = False


def standard_tuning(strings: int, bass: bool | None = None) -> tuple[int, ...] | None:
    """标准调弦。没选乐器时按线数：4、5 条是贝斯，6、7 条是吉他。"""
    if bass and strings == 6:
        return BASS_6
    return TUNINGS.get(strings)


def _kind(duration: Fraction) -> str:
    return {
        Fraction(1, 1): "whole",
        Fraction(1, 2): "half",
        Fraction(1, 4): "quarter",
        Fraction(1, 8): "eighth",
        Fraction(1, 16): "16th",
        Fraction(1, 32): "32nd",
    }.get(duration, "quarter")


def _time(meter: Fraction) -> tuple[int, int]:
    """拍号的写法：读到的拍号照印出来的写（6/8 不写成 3/4），推出来的按四分音符写，不整的按八分音符。"""
    if getattr(meter, "beats", None):
        return meter.beats, meter.beat_type
    quarters = meter * 4
    if quarters.denominator == 1:
        return int(quarters), 4
    eighths = meter * 8
    return int(eighths), 8


_REST_PIECES = (
    (Fraction(1), "whole", 0),
    (Fraction(3, 4), "half", 1),
    (Fraction(1, 2), "half", 0),
    (Fraction(3, 8), "quarter", 1),
    (Fraction(1, 4), "quarter", 0),
    (Fraction(3, 16), "eighth", 1),
    (Fraction(1, 8), "eighth", 0),
    (Fraction(1, 16), "16th", 0),
    (Fraction(1, 32), "32nd", 0),
)


def _rest_notes(meter: Fraction) -> list[ScoreNote]:
    """整小节休止拆成带类型的几个休止（5/4 是全休止加四分休止，3/4 是附点二分休止）。"""
    notes: list[ScoreNote] = []
    left = Fraction(meter)
    for value, kind, dots in _REST_PIECES:
        while left >= value:
            notes.append(ScoreNote(value, rest=True, kind=kind, dots=dots))
            left -= value
    return notes or [ScoreNote(Fraction(meter), rest=True, kind="whole")]


def _measure_keys(measures: list[ScoreMeasure], start: int) -> list[int]:
    """每小节用的调号：开头用全曲调号，小节开头印了新调号就从那里换。"""
    keys: list[int] = []
    current = start
    for measure in measures:
        if measure.fifths is not None:
            current = measure.fifths
        keys.append(current)
    return keys
