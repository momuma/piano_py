# -*- coding: utf-8 -*-
"""
键盘钢琴（GUI 版）—— 用数字键盘模拟钢琴三个音区

键位规则：
    Ctrl + 数字  -> 低音区（降一个八度）
    单数字      -> 中音区
    Alt  + 数字  -> 高音区（升一个八度）

音阶映射（简谱思路）：
    1 2 3 4 5 6 7  -> do re mi fa sol la si (C4 D4 E4 F4 G4 A4 B4)
    8 9 0          -> 高音 do re mi (C5 D5 E5)

界面：
    仿真钢琴键盘（白键/黑键/红呢条/琴体面板）+ Synthesia 风格彩色
    指示牌：每个琴键上方用音区颜色标注对应的数字键；按键时琴键下沉
    染色、键根泛光；键盘范围随音阶自动伸缩；鼠标可点按任意琴键。
    按住琴键持续发声，松开后 0.15s 内止音；支持复音（和弦）。
    顶部可选主音（C~B）与音阶（大调/小调/五声/布鲁斯/半音阶），
    数字键 1..0 依次对应所选音阶的第 1~10 级（跨八度续接）。

其他：
    ESC 或窗口右上角"退出"按钮关闭程序
    主键盘顶行数字 / 小键盘数字均可（小键盘需开启 NumLock）

依赖：keyboard  numpy  sounddevice  （tkinter 为 Python 标准库自带）
"""

import queue
import sys
import threading
from collections import Counter

import numpy as np
import sounddevice as sd
import keyboard
import tkinter as tk
from tkinter import ttk, messagebox

# ----------------------------- 可调参数 -----------------------------
SAMPLE_RATE = 44100        # 采样率
MASTER_GAIN = 0.35         # 总音量（防止复音爆音，GUI 滑杆可实时调整）
RELEASE_FADE = 0.15         # 松键止音时长（秒）
MAX_VOICES = 24             # 同时发声上限
BASE_MIDI = 60              # 中音区基准：C4 = MIDI 60（数字 1 = 中音区主音）
CACHE_LIMIT = 48            # 音色缓存条数上限（换音阶会累积，防止内存膨胀）

# 数字键顺序：1..9、0 依次对应所选音阶的第 1~10 级
KEY_ORDER = ['1', '2', '3', '4', '5', '6', '7', '8', '9', '0']
DIGIT_INDEX = {d: i for i, d in enumerate(KEY_ORDER)}

# 音阶库：调式名 -> 一个八度内的半音排列（0 = 主音）
SCALES = {
    '大调':     (0, 2, 4, 5, 7, 9, 11),
    '自然小调': (0, 2, 3, 5, 7, 8, 10),
    '和声小调': (0, 2, 3, 5, 7, 8, 11),
    '大调五声': (0, 2, 4, 7, 9),
    '小调五声': (0, 3, 5, 7, 10),
    '布鲁斯':   (0, 3, 5, 6, 7, 10),
    '半音阶':   tuple(range(12)),
}

NOTE_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']


def midi_name(midi: int) -> str:
    return f"{NOTE_NAMES[midi % 12]}{midi // 12 - 1}"


def midi_freq(midi: int) -> float:
    return 440.0 * 2.0 ** ((midi - 69) / 12.0)


class ScaleModel:
    """音阶模型：数字键 1..0 依次映射到所选音阶的第 1~10 级。

    主音决定起点，调式决定音级间距；音级不足 10 个的音阶（如五声）
    自动跨八度续接。
    """

    def __init__(self, root: int = 0, mode: str = '大调'):
        self.root = root      # 0=C, 1=C#, ..., 11=B
        self.mode = mode      # SCALES 的键名

    def semitone(self, digit: str) -> int:
        """数字键相对 BASE_MIDI 的半音数。"""
        steps = SCALES[self.mode]
        k = DIGIT_INDEX[digit]
        return self.root + 12 * (k // len(steps)) + steps[k % len(steps)]

    def midi(self, digit: str, semitone_offset: int = 0) -> int:
        """数字键的 MIDI 音高；semitone_offset 为音区偏移（低音 -12 / 高音 +12）。"""
        return BASE_MIDI + self.semitone(digit) + semitone_offset

    def describe(self) -> str:
        return f"{NOTE_NAMES[self.root]} {self.mode}"


# ----------------------------- 音色合成 -----------------------------
def synth_note(midi: int, sr: int = SAMPLE_RATE) -> np.ndarray:
    """合成一个钢琴音色的音符波形（谐波叠加 + 弦的非谐性 + 击弦噪声）。

    低音音符谐波多、衰减慢；高音音符谐波少、衰减快。
    返回 float32 波形，峰值归一化到 0.9。
    """
    freq = midi_freq(midi)
    # 音符总时长：低音拖得长，高音短
    dur = float(np.clip(np.interp(midi, [48, 60, 84], [5.5, 4.0, 1.8]), 1.5, 6.0))
    n = int(sr * dur)
    t = np.arange(n) / sr
    rng = np.random.default_rng(midi)  # 每个音符固定随机种子，听感稳定

    # 弦的刚性非谐性系数：低音琴弦粗、非谐性明显
    inharm_b = float(np.interp(midi, [36, 100], [3e-4, 1e-5]))
    # 谐波数量：低音 18 个，高音 6 个
    n_partials = int(np.clip(np.interp(midi, [48, 88], [18, 6]), 5, 18))
    # 基础衰减时间常数（整体慢衰成分）
    base_tau = dur * 0.55

    out = np.zeros(n)
    for k in range(1, n_partials + 1):
        partial = k * freq * np.sqrt(1.0 + inharm_b * k * k)  # 非谐泛音频率
        if partial > 0.45 * sr:
            break
        amp = max(0.0, 1.0 / k ** 1.9 * (1.0 + 0.15 * rng.standard_normal()))
        tau = base_tau / (1.0 + 0.55 * (k - 1))               # 高次谐波衰减更快
        phase = rng.uniform(0.0, 2.0 * np.pi)
        out += amp * np.exp(-t / tau) * np.sin(2.0 * np.pi * partial * t + phase)

    # 击弦瞬态噪声（琴槌敲击的头几毫秒）
    hammer_n = int(0.004 * sr)
    out[:hammer_n] += 0.25 * np.exp(-np.arange(hammer_n) / (0.0012 * sr)) \
        * rng.standard_normal(hammer_n)

    # 起音斜坡，避免爆音
    attack_n = max(1, int(0.006 * sr))
    out[:attack_n] *= np.linspace(0.0, 1.0, attack_n)

    peak = float(np.max(np.abs(out)))
    if peak > 0:
        out *= 0.9 / peak
    return out.astype(np.float32)


class Voice:
    """一个正在发声的音符。"""

    __slots__ = ('midi', 'samples', 'pos', 'release', 'gain')

    def __init__(self, midi: int, samples: np.ndarray, gain: float):
        self.midi = midi
        self.samples = samples
        self.pos = 0
        self.release = None  # 松键时的采样位置（None = 仍被按住）
        self.gain = gain


class PianoEngine:
    """混音引擎：sounddevice 回调里把所有活动音符叠加输出。"""

    def __init__(self, sr: int = SAMPLE_RATE):
        self.sr = sr
        self.fade = int(RELEASE_FADE * sr)
        self.lock = threading.Lock()
        self.voices = []
        self.cache = {}  # midi -> 波形
        self.stream = None
        self.master_gain = MASTER_GAIN  # GUI 音量滑杆实时修改

    # ---- 音色管理 ----
    def get_wave(self, midi: int) -> np.ndarray:
        wave = self.cache.get(midi)
        if wave is None:
            wave = synth_note(midi, self.sr)
            self.cache[midi] = wave
            self._trim_cache()
        return wave

    def _trim_cache(self) -> None:
        """限制音色缓存大小（Voice 持有波形引用，淘汰不影响正在响的音）。"""
        if len(self.cache) <= CACHE_LIMIT:
            return
        in_use = {v.midi for v in self.voices}
        for m in list(self.cache):
            if len(self.cache) <= CACHE_LIMIT:
                break
            if m not in in_use:
                del self.cache[m]

    def preload(self, midis) -> None:
        for m in midis:
            self.get_wave(m)

    @staticmethod
    def loudness_gain(midi: int) -> float:
        """等响度补偿：低频提升一点，否则低音听起来偏弱。"""
        return float(np.clip((440.0 / midi_freq(midi)) ** 0.25, 0.8, 1.5))

    # ---- 触发 / 止音 ----
    def note_on(self, midi: int) -> None:
        # 预加载未完成时同步现做（约几十毫秒），宁可慢一点也不丢音
        wave = self.get_wave(midi)
        with self.lock:
            if len(self.voices) >= MAX_VOICES:
                self.voices.pop(0)
            self.voices.append(Voice(midi, wave, self.loudness_gain(midi)))

    def note_off(self, midi: int) -> None:
        """松键：给该音符最近触发的那个 Voice 启动快速淡出。"""
        with self.lock:
            for v in reversed(self.voices):
                if v.midi == midi and v.release is None:
                    v.release = v.pos
                    break

    # ---- 音频回调（PortAudio 线程）----
    def _callback(self, outdata, frames, _time_info, _status):
        outdata.fill(0.0)
        with self.lock:
            alive = []
            for v in self.voices:
                n = min(frames, len(v.samples) - v.pos)
                if n <= 0:
                    continue
                seg = v.samples[v.pos:v.pos + n] * v.gain
                if v.release is not None:
                    k = (np.arange(v.pos, v.pos + n) - v.release) / self.fade
                    seg *= np.clip(1.0 - k, 0.0, 1.0)
                outdata[:n, 0] += seg
                outdata[:n, 1] += seg
                v.pos += n
                finished = v.pos >= len(v.samples) or (
                    v.release is not None and v.pos - v.release >= self.fade)
                if not finished:
                    alive.append(v)
            self.voices = alive
        outdata *= self.master_gain
        np.clip(outdata, -1.0, 1.0, out=outdata)

    def start(self) -> None:
        self.stream = sd.OutputStream(
            samplerate=self.sr, channels=2, dtype='float32',
            callback=self._callback, blocksize=0, latency='low')
        self.stream.start()


# ----------------------------- 键盘监听 -----------------------------
def normalize_digit(name: str):
    """把按键名归一化成数字字符。

    Windows 下主键盘顶行数字与小键盘数字在 keyboard 库中都叫 '0'..'9'；
    兼容其他平台可能的 'keypad 1' / 'num 1' 命名。
    """
    name = (name or '').strip().lower()
    if len(name) == 1 and name.isdigit():
        return name
    if len(name) > 6:
        return None
    for prefix in ('keypad ', 'num ', 'kp '):
        if name.startswith(prefix):
            rest = name[len(prefix):]
            if len(rest) == 1 and rest.isdigit():
                return rest
    return None


class KeyboardPiano:
    """全局键盘钩子：把按键翻译成音符事件。

    音频触发直接在钩子线程完成；GUI 显示事件推入队列，
    由界面线程轮询取用（tkinter 不能跨线程调用）。
    """

    def __init__(self, engine: PianoEngine, model: ScaleModel,
                 event_q: 'queue.Queue'):
        self.engine = engine
        self.model = model
        self.q = event_q
        self.held = {}  # (键名, 扫描码) -> midi，防自动重复并记录松键音高

    # 按下琴键 -> 音高（音高按当前音阶计算）
    def midi_for(self, digit: str) -> int:
        if keyboard.is_pressed('ctrl'):
            return self.model.midi(digit, -12)   # Ctrl + 数字 -> 低音区
        if keyboard.is_pressed('alt'):
            return self.model.midi(digit, +12)   # Alt + 数字 -> 高音区
        return self.model.midi(digit)            # 单数字 -> 中音区

    def on_key_event(self, event):
        name = event.name
        digit = normalize_digit(name)
        key_id = (name, event.scan_code)

        if event.event_type == keyboard.KEY_DOWN:
            if name == 'esc':
                self.q.put(('quit',))
                return
            if digit is None:
                return
            if key_id in self.held:   # 系统按键自动重复，忽略
                return
            midi = self.midi_for(digit)
            self.held[key_id] = midi
            self.engine.note_on(midi)
            self.q.put(('note', midi, 'on'))
        else:  # KEY_UP
            if key_id in self.held:
                midi = self.held.pop(key_id)
                self.engine.note_off(midi)
                self.q.put(('note', midi, 'off'))


def scale_midis(model: ScaleModel) -> list:
    """三个音区会用到的（去重排序）全部音高，用于预生成音色。"""
    return sorted({model.midi(d, off) for d in KEY_ORDER for off in (-12, 0, 12)})


# ----------------------------- 图形界面 -----------------------------
WHITE_SEMI = {0, 2, 4, 5, 7, 9, 11}   # 白键：音高对 12 取模的集合
BG = '#101014'                        # 窗口底色
PANEL = '#1b1b21'                     # 琴体面板色
FG = '#e8e8ec'                        # 常规文字色

# 音区定义：(名称, 修饰键提示, 音区偏移, 指示牌色, 按键高亮样式)
#   高亮样式 = (键面染色, 键面暗部, 光晕三档色(浅/中/深), 黑键键鼻色)
REGIONS = (
    ('低音', 'Ctrl+数字', -12, '#4a90d9',
     ('#c9dcf3', '#a9c3e6', ('#dce9fa', '#b6d1f2', '#4a90d9'), '#4a90d9')),
    ('中音', '数字', 0, '#58c472',
     ('#cdeed6', '#a5dcb6', ('#dcf4e2', '#bceac7', '#58c472'), '#58c472')),
    ('高音', 'Alt+数字', 12, '#f0a437',
     ('#fbe5c2', '#f2cd93', ('#fde8c9', '#f9d4a5', '#f0a437'), '#f0a437')),
)
# 未映射数字键的琴键（鼠标自由弹奏）用中性金色
NEUTRAL_STYLE = ('#f2e3ae', '#d9c887', ('#f7ecb9', '#eedd8c', '#d4b23f'),
                 '#d4b23f')


def is_black_key(midi: int) -> bool:
    return midi % 12 not in WHITE_SEMI


class PianoCanvas(tk.Canvas):
    """仿真钢琴键盘：白键 + 黑键 + 红呢条 + 上方彩色指示牌，全部手绘。

    键盘范围随音阶动态伸缩（set_range）；指示牌标注每个琴键对应的
    数字键与音区颜色（set_chips）；按下时琴键下沉、染色、键根泛光。
    """

    WHITE_W, WHITE_H = 34, 150
    BLACK_W, BLACK_H = 20, 92
    MARGIN = 16               # 键盘左右留白
    CHIP_W, CHIP_H = 16, 17   # 指示牌尺寸
    TOP_GAP = 12              # 指示牌与琴键间距（光晕显示区）

    def __init__(self, master, on_note):
        super().__init__(master, width=100, height=64, bg=BG,
                         highlightthickness=0, bd=0)
        self.on_note = on_note           # 回调 on_note(midi, down)
        self.lo = self.hi = None         # 键盘覆盖的 MIDI 范围
        self.base_white = None           # 范围内第一个白键
        self.keys = {}                   # midi -> dict(x0, x1, black)
        self.pressed = {}                # midi -> 高亮样式（None=未按）
        self.chip_map = {}               # midi -> [(颜色, 数字)]
        self.key_top = 0
        self._mouse_midi = None
        self.bind('<ButtonRelease-1>', self._release)

    # ---- 几何布局 ----
    def white_index(self, midi: int) -> int:
        """midi -> 白键序号（范围内第一个白键为 0；黑键返回其左侧白键序号）。"""
        n = 0
        for m in range(self.base_white, midi + 1):
            if m % 12 in WHITE_SEMI:
                n += 1
        return n - 1

    def set_range(self, lo: int, hi: int) -> None:
        """设定键盘覆盖的 MIDI 范围并整幅重画。"""
        self.lo, self.hi = lo, hi
        m = lo
        while m % 12 not in WHITE_SEMI:
            m += 1
        self.base_white = m
        top_white = hi
        while top_white % 12 not in WHITE_SEMI:
            top_white -= 1
        n_white = self.white_index(top_white) + 1
        self.key_top = self.CHIP_H + self.TOP_GAP
        width = (self.MARGIN * 2 + n_white * self.WHITE_W
                 + (self.BLACK_W // 2 if is_black_key(hi) else 0))
        self.config(width=width, height=self.key_top + self.WHITE_H + 6)

        self.keys = {}
        for midi in range(lo, hi + 1):
            if is_black_key(midi):
                boundary = self.MARGIN + (self.white_index(midi - 1) + 1) * self.WHITE_W
                x0 = max(2, boundary - self.BLACK_W // 2)
                self.keys[midi] = dict(x0=x0, x1=x0 + self.BLACK_W, black=True)
            else:
                x0 = self.MARGIN + self.white_index(midi) * self.WHITE_W
                self.keys[midi] = dict(x0=x0, x1=x0 + self.WHITE_W, black=False)
        self.pressed = {}

        # 绘制顺序：面板 -> 红呢条 -> 白键 -> 黑键 -> 指示牌
        self.delete('all')
        self.create_rectangle(6, 2, width - 6, self.key_top - 8,
                              fill=PANEL, outline='#2c2c34')
        self.create_rectangle(self.MARGIN - 6, self.key_top - 6,
                              width - self.MARGIN + 6, self.key_top,
                              fill='#5e1c26', outline='#7d2634')
        for midi in sorted(self.keys):
            if not self.keys[midi]['black']:
                self._draw_key(midi)
        for midi in sorted(self.keys):
            if self.keys[midi]['black']:
                self._draw_key(midi)
        for midi in self.keys:
            self.tag_bind(f'k{midi}', '<Button-1>',
                          lambda e, m=midi: self._press(m))
        self.set_chips(self.chip_map)

    # ---- 指示牌：标注每个琴键对应的数字键 ----
    def set_chips(self, mapping: dict) -> None:
        self.chip_map = mapping
        self.delete('chip')
        for midi, items in sorted(mapping.items()):
            k = self.keys.get(midi)
            if k is None:
                continue
            cx = (k['x0'] + k['x1']) / 2
            xs = cx - (len(items) * (self.CHIP_W + 2) - 2) / 2
            for i, (color, digit) in enumerate(items):
                x0 = xs + i * (self.CHIP_W + 2)
                self.create_rectangle(x0, 1, x0 + self.CHIP_W, 1 + self.CHIP_H,
                                      fill=color, outline=BG, tags='chip')
                self.create_text(x0 + self.CHIP_W / 2, 1 + self.CHIP_H / 2,
                                 text=digit, fill='white',
                                 font=('Microsoft YaHei UI', 8, 'bold'),
                                 tags='chip')

    # ---- 按键状态 ----
    def set_pressed(self, midi: int, style) -> None:
        """style 为 None 表示松开；为高亮样式元组表示按下。"""
        if self.pressed.get(midi) == style:
            return
        self.pressed[midi] = style
        if midi in self.keys:
            self._draw_key(midi)

    def _draw_key(self, midi: int) -> None:
        tag = f'k{midi}'
        self.delete(tag)
        k = self.keys[midi]
        style = self.pressed.get(midi)
        x0, x1 = k['x0'], k['x1']
        top = self.key_top + (3 if style else 0)   # 按下时琴键下沉
        if style:
            body, dark, glow, strip = style
            for i in range(3):                      # 光晕：越靠键根越浓
                self.create_rectangle(x0 + 3, self.key_top - 9 + 3 * i,
                                      x1 - 3, self.key_top - 6 + 3 * i,
                                      fill=glow[i], outline='', tags=tag)
        else:
            body, dark, strip = '#f7f7f2', '#d9d9d5', '#2f2f38'
        if k['black']:
            self._draw_black(midi, tag, x0, x1, top, bool(style), strip)
        else:
            self._draw_white(midi, tag, x0, x1, top, body, dark)
            if self.find_withtag('blacks'):
                self.tag_lower(tag, 'blacks')   # 白键永远垫在黑键之下

    def _draw_white(self, midi, tag, x0, x1, top, body, dark) -> None:
        h = self.WHITE_H
        self.create_rectangle(x0 + 1, top, x1 - 1, top + h,
                              fill=body, outline='#bdbdb8', tags=tag)
        self.create_rectangle(x0 + 1, top, x1 - 1, top + 5,
                              fill=dark, outline='', tags=tag)      # 键根阴影
        self.create_rectangle(x0 + 2, top + h - 6, x1 - 2, top + h,
                              fill=dark, outline='', tags=tag)      # 键前缘
        self.create_text((x0 + x1) / 2, top + h - 16, text=midi_name(midi),
                         fill='#90908c', font=('Microsoft YaHei UI', 7),
                         tags=tag)

    def _draw_black(self, midi, tag, x0, x1, top, pressed, strip) -> None:
        h = self.BLACK_H
        tags = (tag, 'blacks')
        self.create_rectangle(x0, top, x1, top + h,
                              fill='#34343e' if pressed else '#23232a',
                              outline='#050508', tags=tags)
        self.create_rectangle(x0 + 1, top + 2, x0 + 4, top + h - 8,
                              fill='#3d3d47', outline='', tags=tags)  # 左侧反光
        self.create_rectangle(x1 - 4, top + 2, x1 - 1, top + h - 8,
                              fill='#141419', outline='', tags=tags)  # 右侧阴影
        self.create_rectangle(x0 + 2, top + h - 12, x1 - 2, top + h,
                              fill=strip, outline='', tags=tags)       # 键鼻
        self.create_text((x0 + x1) / 2, top + 13, text=midi_name(midi),
                         fill='#9c9ca8', font=('Microsoft YaHei UI', 6),
                         tags=tags)

    # ---- 鼠标点按 ----
    def _press(self, midi: int) -> None:
        self._mouse_midi = midi
        self.on_note(midi, True)

    def _release(self, _event) -> None:
        if self._mouse_midi is not None:
            self.on_note(self._mouse_midi, False)
            self._mouse_midi = None


class PianoGUI:
    FONT = ('Microsoft YaHei UI', 10, 'bold')

    def __init__(self, root: tk.Tk, engine: PianoEngine,
                 model: ScaleModel, event_q: 'queue.Queue'):
        self.root = root
        self.engine = engine
        self.model = model
        self.q = event_q
        self.held = Counter()      # midi -> 按住次数（键盘+鼠标可能叠加）
        self.key_styles = {}       # midi -> 按键高亮样式
        self._last_playing = ''

        root.title('键盘钢琴 · Ctrl+数字=低音  数字=中音  Alt+数字=高音')
        root.configure(bg=BG)
        root.resizable(False, False)
        self._setup_style()
        self._build_top()
        self._build_scale_bar()
        self.canvas = PianoCanvas(root, on_note=self._mouse)
        self.canvas.pack(padx=6, pady=(0, 2))
        self._build_status()
        root.protocol('WM_DELETE_WINDOW', self.quit_app)
        self._apply_scale()     # 布局键盘、画指示牌并后台预加载音色
        self.poll()

    # ---- 界面搭建 ----
    def _setup_style(self):
        style = ttk.Style(self.root)
        style.theme_use('clam')
        style.configure('Piano.TCombobox', fieldbackground='#26262e',
                        background='#26262e', foreground=FG, arrowcolor=FG,
                        bordercolor='#3a3a44', lightcolor='#26262e',
                        darkcolor='#26262e', selectbackground='#4a4a56',
                        selectforeground='#ffffff')
        style.map('Piano.TCombobox',
                  fieldbackground=[('readonly', '#26262e')],
                  foreground=[('readonly', FG)])
        self.root.option_add('*TCombobox*Listbox.background', '#26262e')
        self.root.option_add('*TCombobox*Listbox.foreground', FG)
        self.root.option_add('*TCombobox*Listbox.selectBackground', '#4a4a56')
        self.root.option_add('*TCombobox*Listbox.selectForeground', '#ffffff')
        style.configure('Piano.Horizontal.TScale', background=PANEL,
                        troughcolor='#33333c', bordercolor=PANEL,
                        lightcolor='#4a4a56', darkcolor='#33333c')

    def _build_top(self):
        top = tk.Frame(self.root, bg=BG)
        top.pack(fill='x', padx=14, pady=(10, 2))
        tk.Label(top, text='🎹 键盘钢琴', bg=BG, fg=FG,
                 font=('Microsoft YaHei UI', 13, 'bold')).pack(side='left')
        legend = tk.Frame(top, bg=BG)
        legend.pack(side='left', padx=18)
        for name, hint, _off, color, _style in REGIONS:
            tk.Label(legend, text=f' {hint} {name} ', bg=color, fg='white',
                     font=('Microsoft YaHei UI', 8, 'bold')
                     ).pack(side='left', padx=3)
        tk.Button(top, text='退出 (ESC)', font=self.FONT, cursor='hand2',
                  command=self.quit_app, bg='#3a3a44', fg=FG, relief='flat',
                  bd=0, padx=10, activebackground='#52525e',
                  activeforeground='white').pack(side='right')
        vol = ttk.Scale(top, from_=5, to=90, orient='horizontal',
                        style='Piano.Horizontal.TScale', length=130,
                        command=self._on_volume)
        vol.set(int(self.engine.master_gain * 100))
        vol.pack(side='right', padx=(0, 10))
        tk.Label(top, text='音量', bg=BG, fg=FG,
                 font=('Microsoft YaHei UI', 9)).pack(side='right')

    def _build_scale_bar(self):
        bar = tk.Frame(self.root, bg=BG)
        bar.pack(fill='x', padx=14, pady=(2, 4))
        tk.Label(bar, text='主音', bg=BG, fg=FG,
                 font=('Microsoft YaHei UI', 9)).pack(side='left')
        self.root_box = ttk.Combobox(bar, values=NOTE_NAMES, width=4,
                                     state='readonly', font=self.FONT,
                                     style='Piano.TCombobox')
        self.root_box.set(NOTE_NAMES[self.model.root])
        self.root_box.pack(side='left', padx=(3, 14))
        self.root_box.bind('<<ComboboxSelected>>', lambda e: self._apply_scale())
        tk.Label(bar, text='音阶', bg=BG, fg=FG,
                 font=('Microsoft YaHei UI', 9)).pack(side='left')
        self.mode_box = ttk.Combobox(bar, values=list(SCALES), width=8,
                                     state='readonly', font=self.FONT,
                                     style='Piano.TCombobox')
        self.mode_box.set(self.model.mode)
        self.mode_box.pack(side='left', padx=(3, 14))
        self.mode_box.bind('<<ComboboxSelected>>', lambda e: self._apply_scale())
        self.scale_info = tk.StringVar()
        tk.Label(bar, textvariable=self.scale_info, bg=BG, fg='#7fd48f',
                 font=('Microsoft YaHei UI', 9)).pack(side='right')

    def _build_status(self):
        bar = tk.Frame(self.root, bg=BG)
        bar.pack(fill='x', padx=14, pady=(2, 0))
        self.status_var = tk.StringVar()
        tk.Label(bar, textvariable=self.status_var, bg=BG, fg='#8a8a95',
                 font=('Microsoft YaHei UI', 9)).pack(side='left')
        self.playing_var = tk.StringVar()
        tk.Label(bar, textvariable=self.playing_var, bg=BG, fg='#7fd48f',
                 font=('Microsoft YaHei UI', 9, 'bold')).pack(side='right')
        tk.Label(self.root, bg=BG, fg='#6a6a75',
                 font=('Microsoft YaHei UI', 8),
                 text='主键盘顶行 / 小键盘均可 · 按住发声、松开止音 · 支持和弦 · '
                      '鼠标可点按任意琴键 · ESC 退出'
                 ).pack(padx=14, pady=(0, 8))

    # ---- 事件处理 ----
    def _mouse(self, midi: int, down: bool) -> None:
        if down:
            self.engine.note_on(midi)
        else:
            self.engine.note_off(midi)
        self.q.put(('note', midi, 'on' if down else 'off'))

    def _on_volume(self, value: str) -> None:
        self.engine.master_gain = float(value) / 100.0

    # ---- 音阶调整 ----
    def _apply_scale(self) -> None:
        self.model.root = NOTE_NAMES.index(self.root_box.get())
        self.model.mode = self.mode_box.get()
        midis = scale_midis(self.model)
        chips, styles = {}, {}
        for name, hint, off, color, style in REGIONS:
            for d in KEY_ORDER:
                m = self.model.midi(d, off)
                chips.setdefault(m, []).append((color, d))
                styles.setdefault(m, style)
        self.key_styles = styles
        self.canvas.set_range(min(midis), max(midis))
        self.canvas.set_chips(chips)
        self.scale_info.set(f"当前：{self.model.describe()}"
                            f"（1 = {midi_name(self.model.midi('1'))}）")
        self.set_status('正在加载音色……')
        threading.Thread(target=self._preload, daemon=True).start()

    def _preload(self) -> None:
        try:
            self.engine.preload(scale_midis(self.model))
            self.q.put(('ready',))
        except Exception as exc:  # 音色生成失败也不能卡住界面
            self.q.put(('error', str(exc)))

    def set_status(self, text: str) -> None:
        self.status_var.set('状态：' + text)

    def quit_app(self) -> None:
        self.root.destroy()

    def _note(self, midi: int, onoff: str) -> None:
        if onoff == 'on':
            self.held[midi] += 1
        else:
            self.held[midi] -= 1
            if self.held[midi] <= 0:
                del self.held[midi]

    def poll(self) -> None:
        """界面线程轮询队列：处理音符事件并刷新高亮。"""
        quit_flag = False
        try:
            while True:
                ev = self.q.get_nowait()
                if ev[0] == 'note':
                    self._note(ev[1], ev[2])
                elif ev[0] == 'ready':
                    self.set_status('音色已就绪')
                elif ev[0] == 'error':
                    self.set_status('音色加载失败：' + ev[1])
                elif ev[0] == 'quit':
                    quit_flag = True
                    break
        except queue.Empty:
            pass
        self._refresh_playing()
        self._refresh_lights()
        if quit_flag:
            self.quit_app()
            return
        self.root.after(25, self.poll)

    def _refresh_playing(self) -> None:
        notes = sorted(self.held)
        text = '♪ ' + '  '.join(midi_name(m) for m in notes) if notes else '♪ …'
        if text != self._last_playing:
            self._last_playing = text
            self.playing_var.set(text)

    def _refresh_lights(self) -> None:
        for midi in self.canvas.keys:
            if self.held.get(midi, 0) > 0:
                self.canvas.set_pressed(
                    midi, self.key_styles.get(midi, NEUTRAL_STYLE))
            else:
                self.canvas.set_pressed(midi, None)


# ----------------------------- 主程序 -----------------------------
def main() -> None:
    # 重定向输出时也用 UTF-8，避免中文乱码
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

    engine = PianoEngine()
    try:
        engine.start()
    except sd.PortAudioError as exc:
        root = tk.Tk()
        root.withdraw()
        messagebox.showerror('键盘钢琴', f'无法打开音频输出设备：\n{exc}')
        sys.exit(1)

    model = ScaleModel()   # 默认 C 大调
    event_q = queue.Queue()
    piano = KeyboardPiano(engine, model, event_q)
    keyboard.hook(piano.on_key_event)

    root = tk.Tk()
    gui = PianoGUI(root, engine, model, event_q)

    try:
        root.mainloop()
    finally:
        keyboard.unhook_all()
        try:
            engine.stream.stop()
            engine.stream.close()
        except Exception:
            pass


if __name__ == '__main__':
    main()
