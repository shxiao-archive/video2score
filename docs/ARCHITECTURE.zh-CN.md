[English](ARCHITECTURE.md) | **简体中文**

# 视频动态乐谱转谱流水线（架构速查）

> 完整设计说明与细节见 [SPECIFICATION.zh-CN.md](SPECIFICATION.zh-CN.md)。

---

## 1. 核心流水线

```text
视频源
  │  survey.survey         --> 抽帧判谱面类型（谱带 / 整页视图），试读定要不要放大；纸铺满画面宽、多行谱竖着滚动的也算整页
  ▼
逐帧（默认每 0.33 秒取一帧）
  │  frames.score_box      --> 框出谱面区域（整页白纸或横贯谱带）
  │  staff.find_systems    --> 找 4/5/6 条等距谱线、配对五线谱与 TAB、找小节线
  │  measures              --> 切出两侧有小节线的完整小节，取小节号区域
  ▼
track.Tracker              --> 跨帧算整体位移，把小节对到已有槽位
  │  ocr / numbers         --> 局部对比度二值化、投影切字、灰度模板读号
  │  order.arrange         --> 拆误并、按最长递增子序列排序、补漏号、清离群号
  │  clean.render_slot     --> 帧间对齐、去彩色光标、淡谱细笔画提黑度（lift_faint）、多帧中位数投票、重画谱线
  ▼
layout / header            --> 统一线距、拉齐行宽，输出 score.pdf
  │  tab / rhythm / marks  --> 读品位、符干/符杠/连音时值和演奏法
  │  tabscore              --> 拍号守恒修正，组装双行谱 → score.musicxml
  ▼
gpfile / engrave           --> 导出 .gp / .gpx / .gp5，经 alphaTab 导出排版 PDF
```

找小节（`MeasureFinder.scan`）用 2 个线程先算后面几帧，按原顺序收：黑底白字的方向猜错了就当场重算，结果和逐帧算的逐字节一样。清洗（`run._clean_slots`）用最多 4 个线程并行清洗并按原顺序收集（`clean` 改用排序取中位数，不再依赖非线程安全的 `warnings.catch_warnings`），结果与串行逐字节一致。导入 `measures` 时设两个进程级开关：线程切换间隔 0.5 毫秒（默认 5 毫秒，主线程老在等），OpenCV 只用 1 个线程（图小，多线程大半空转，还和上面的线程抢核）；只影响快慢，不影响结果。

`tab`、`rhythm`、`tabscore` 三个模块按职责分到子模块（见 SPECIFICATION 2.2），原模块照旧导出全部名字，`from video2score.tab import ...` 等写法不用改。

PDF 输入（见 SPECIFICATION 2.4）：

```text
PDF（打谱软件导出的矢量谱，要有五线谱）--> vectorpdf / reference（轮廓画的符号先经 outline 认回字形）：直接读文字与线条 --> score.musicxml --> 导出
```

---

## 2. 核心记号判定速查

| 记号 | 判定规则（线距 $S_p$ 口径） | 输出到 MusicXML |
|---|---|---|
| **拍号** | 小节开头上下叠放的两个粗体数字；分母只取 2/4/8/16，底端接近最下线 | `<time>` |
| **调号** | 紧跟谱号：升号为双竖笔（间距 $<0.6 S_p$），降号为单竖笔加圆肚；首个升降号距谱号可到 $2.5 S_p$（中间全空时 $4 S_p$）；开头调号优先从行首前缀图读（谱头可能在正向反复线前）；曲中改调要和 TAB 对得上，旧调号明显更对就撤销（`tabscore_tuning._check_key_changes`） | `<key>` |
| **反复线** | 粗细双竖线配线间对称圆点，五线谱和 TAB 都要有（`tab_marks.repeat_signs`）；反向反复线上方的“Nx”读作次数（`marks.read_repeat_times`），未标按两遍算 | `<barline><repeat>` |
| **小节反复** | 五线谱和 TAB 同位置各有一道斜 35°～65°、高 $\ge 1.5 S_p$ 的粗斜杠（`tidy.simile_mark`）；居中为 %，贴小节线为 //（两格各露一半） | 照抄前一（两）格的音 |
| **调弦** | 取行首前缀图各弦最右侧字母，按标准调弦 $\pm 2$ 半音匹配；标准调弦由乐器（`run --instrument bass\|guitar` 或界面选项，记在 manifest）和弦数决定。字母读不出时，`read_job` 用五线谱符头和 TAB 品位逐弦投票兜底（`tuning_from_heads`，升号全写成临时记号时按音名或看得见的升降号纠正偏低的半音，规则见 SPEC 6.1）。印着 “Capo. fret N” 时所有空弦升高 N 个半音（`marks.read_capo`） | `<staff-tuning>` |
| **速度** | 第一小节上方 "♩ = 数字"（谱表上方 $6.5 S_p$ 内，等号后 `c.`/`ca.` 跳过），先找等号再读右侧数字；读不出再读横跨小节图上沿的速度条 `measures/tempo.png`；中途印的新速度只提醒，不写进谱（`tabscore._tempo_changes`） | `<sound tempo>` |
| **品位** | 在弦线附近找字，抹去符干和小节线，拼回被弦线切断的笔画；比弦距高两成以上的粗体大字先量整首字号再读（`tab_glyph._large_digits`）；上下贴着的和弦数字在两弦正中切开（`tab_glyph._part_stacked`）；0/5/6/9 难分时看圈（`tab_segment._by_shape`）；长串数字按字距最匀拆（拆法太多才按空隙）；`1` 连着下面弧线的高块只留上面一个字高重认；字距大的两位数看中间有没有弦线；TAB 里画的休止符、弧线、符干残段不当品位（`tab_segment._in_symbol`） | `<string>` / `<fret>` |
| **括号延音** | TAB 上带括号的数字；括号左右按弯向定，夹在一对括号里的低分数字放宽收下 | 延音线，不新起音 |
| **闷音 (Mute)** | TAB 为 X；五线谱为交叉 X 符头，无实心/空心核；按 TAB 找符干时，上头 0 道、下头恰好 1 道且不连到旁边符干，下头左边有 X、上头右边没有，就定为四分、符头在下头（那一道是 X 的斜臂）；别的情况两头都数取多的；补上的音和邻音之间也看连没连符杠（`rhythm.link_added`） | `<notehead>x</notehead>` |
| **滑音 (Slide)** | 倾斜线段，按五线谱上斜笔中点和前后符头的高度差、横向距离分滑入/滑出；带 "sl." 或弧线为连奏 | `<slide>` / `<slur>` |
| **击弦/勾弦** | 跨音符弧线（中粗两端尖），品位升高为击弦，降低为勾弦 | `<hammer-on>` / `<pull-off>` |
| **装饰音** | TAB 上小一号数字（高宽比 $\ge 1.3$，粗体按宽度放到 1.15），或五线谱小一号符头（`rhythm_heads._small_head`，`stem_event` 返回时值 0），或五线谱 `X` 符头带单独符尾且符干 $\le 2.3 S_p$（`rhythm._GRACE_STEM`）；弧线上方 `H`/`P` 不当连音数字 | `<grace slash="yes"/>` |
| **跳音** | 符头另一侧 $0.5 \sim 2 S_p$ 处的孤立实心圆点，或紧挨在符干末端、那一端符杠外面的圆点（`rhythm_heads._tip_dot`） | `<staccato/>` |
| **重音** | 符头另一侧 $0.75 \sim 4.5 S_p$ 处的 `^`（尖朝外）或 `>`（尖朝右） | `<strong-accent/>` / `<accent/>` |
| **拍弦/勾弦** | TAB 上方正对音符的 "S"（拍）或 "P"（勾）；P 看竖笔右侧上有圈、下截空（不算底部衬线）。印在五线谱上方的也认，但要整首一起定：两种字母各 4 个以上、字高一样、和音的左右错位一致（`tabscore._staff_letters`） | `<?GP <root><bass-attack...>>` |
| **推弦** | TAB 上方垂直实心箭头，或从品位数字右边勾出来的箭头（`tab_glyph.bend_hooks`）；上方小数字为推音幅度，没印的按全音写并提醒 | `<bend-alter>` |
| **闷音 P.M.** | TAB 上方的 `P.M.` 管正下方的音；后面带虚线时，虚线底下的音都算，可以跨小节线（`tab_marks.palm_spans`） | `<play><mute>palm</mute></play>` |
| **斜线符头（纯 TAB）** | TAB 里符干顶上的斜线：把前一个和弦再弹一次（`tabrhythm._slashed`） | 照抄前一个和弦 |
| **符杠/符尾** | 符干端相连的横粗墨段（厚约 $0.45 S_p$）；贯通整列的长竖线是光标，剔除；符干端贴着读图窗口边时外扩 $1.5 S_p$ 重读一次（下沿不超过 TAB 上沿以上 $0.3 S_p$）；最多数三道，压在窗口边上的第三道量到底再数 | 符杠分组；单出小钩写 `forward hook` |
| **连音** | 谱表外瘦高的一位数字（宽 $\le 0.9$ 倍高）；上方无括号的，旁边有另一位的墨或离最近符干超过 $1.2 S_p$ 的是行首小节号 | `<tuplet>` |

---

## 3. 关键异常处理原则

- **小节号冲突**：两边都清楚读出号但不同，不配对，直接放弃该位移。有一格的号清楚地一样、又没有不同号时，没读出号的格图对不上不算冲突；翻页接末尾时，读出的号只有不一样的就不接（`track`）。
- **编号起点**：优先级是钉住的“#29”（`order._heed_pinned`）> 顺着滚不满一屏的谱连续计数（`order._count_along`）> 同一行互相核对（`order._agree_in_rows`）> 单格读数。第 1 小节前面的预备小节没有号，MusicXML 仍从 1 连续编号，所以开头会和画面的号差几格。
- **描边框**：框住正在弹的小节的黑框，小节线定位时不算（`staff._beside_outline`），切小节前从深浅图里擦掉（`measures._erase_outline`）。
- **整屏的号**：一屏的号连成一串时，和前一屏同样成串的号对不上的位移不要（`track._number_run`）。谱带下沿的半行只当追踪参照（`Measure.clipped`），不出小节；一模一样的相邻行看正在弹的那格（`Measure.playing`）或播放光标分辨。
- **排序防误并**：表决小节号以前，先去掉和同一帧右边紧挨着那格对不上的读数（`order._heed_right`）；表决以后，同一行里两格以上的号能一格加一对上时，给没号、错号的格定号（`order._agree_in_rows`）；拆槽位只拆给 4 格内的小节；骨架只缺一个号、格子读数和它只差一位数字时不挪去合并（`order._split` / `_reorder`）。
- **光标切开音符**：对不上上一帧时，往前找最近几帧同位置完好的小节接上；上下均伸出谱线的细竖线视为光标（伸出段被符头、加线盖住几行也算连着），不当小节线。
- **跳页截断的小节**：翻页前后两帧在谱线区域找重叠，拼成一图再切出该小节（`measures.join_screens`），交给断档补漏。放大过的谱、翻页后左边盖着淡谱头的谱也拼（重叠从谱头右边算起）；翻页后开头被固定谱头盖住的那一格也这样拼，拼好的整格换掉被盖住的画面（`order._replace_covered`）。比一屏还宽的小节也这样拼，中间没有整格的帧一帧帧接过去；只凭重叠就能坐实位移的，不用小节号，直接插在左右两格之间（`order._place_stitched`），坐实不了的留空档，照旧提醒“没露全”（`track.unseen_bars`）。
- **钉住谱头的第 1 小节**：谱头右边只露着一个居中的整小节休止时，按休止的位置推出左边界，收作一格（`measures._rest_left`）。
- **加线误判**：低音区密集加线更稀疏、单段短；存疑的 6 线组降级，改选错开一线的 5 线组。
- **中线被压淡**：五线谱只检出 4 条、中间空出两个线距时，放低门槛在空当正中找到细线就补成 5 条；不补两头。下面有 TAB 时，最外一条线被符杠一路压着的也补（`staff.find_staves`、`staff._row_filled`）。
- **谱外假符头**：谱表外的符头要每条加线都穿过符头中心才算（防 `8va`、速度 `♩`）；离别的音不到 1 线距的“全音符”是升降号的洞，去掉（`rhythm_heads._ledgered` / `rhythm._drop_crowded_wholes`）。
- **附点与弧线的细度**：附点圆点中心只收符头上方 0.95、下方 0.4 个线距内（附点不写在符头下面），贴竖笔的附点只在符头上下 0.95 个线距里找（`rhythm_heads._dots`）；弧线粗细五线谱延音线按外沿弧长算，TAB 击勾弦按宽算、按弧长很细（≤0.16 线距，弧顶粘着 H/P 字母）的也收（`tab_marks._arcs`）。
- **补音接延音**：TAB 上没读到、按符头补出的音，五线谱上有延音弧线且前音同高时接成延音（`tabscore._notes_from_heads`）。
- **五弦 TAB 消歧**：上下两组线距差 >15% 时，线距大的是 TAB；仅一组 5 线且无法区分时用 `--notation tab`。TAB 也可以印在五线谱上方：截图保持原样，`tabscore.read_job` 读谱前先重排每个小节（`_staff_first`）。
- **清洗图补漏与仲裁**：原图投票后再读一遍清洗图。漏掉的音只要清洗图读得有把握就补上；投票没把握或两位数只读出一位时，清洗图同位置置信度 $\ge 0.85$ 才替换，其余只补不改。
- **拍号守恒修正**：小节时值超限时，依次尝试删误读休止符、连杠四分改八分、单一三连音或附点修正。
- **小字号与三十二分休止符**：只有正常六成多大的四分、八分休止，要正好在谱表正中、形状对得上才认；十六分休止的圆头和斜杆比粗细，抹线切开的接起来数；三个圆头是三十二分休止，可夹在符杠组里（`rhythm._rests` / `_knobs` / `_three_knobs`）。
- **半透明谱带与淡谱头**：框留到看得见的谱带上沿（最多 10 个线距）；五分之一以上底色偏暗时按底色重算深浅（`measures._veiled_ground`）。谱带后面的画面不动时，从全片取帧学纸色（`MeasureFinder.learn_paper`）。谱头淡淡钉在左边时先还原深浅再按固定谱头处理（`measures._dim_header`），第一整格紧接着谱头时钉住的号就是它的号（`FrameMeasures.pinned_whole`）；淡谱头上的调号、拍号按格投票，组装乐谱时用来补上藏在谱头底下的变化（`measures.json` 的 `pinned_key` / `pinned_meter`）。
- **补音接记号**：按符头补出来的音，补完再和同弦前一个音接滑音、击弦、勾弦（`tabscore_link._link_filled`）。
- **两位数里不画弦线**：重画 TAB 弦线时，字距大的两位数中间原图没有线就留空（`tidy._join_wide_digits`）。
- **五线谱 X 符头**：按四条斜臂、四个缺口认；TAB 印了数字的保留品位、只标闷音（`rhythm_heads._x_shaped` / `tabscore_link._x_frets`）。
- **谱线发虚的谱**：先去掉虚线再数符尾、附点；两道淡边合成一根符干，符尾不当符头（`rhythm._without_soft_lines` / `_soft_stems` / `_on_flag`）。
- **数字重印的延音**：两边都画弧线、同弦同品的接成延音，和弦也接；全谱延音大多不印数字时不接（`tabscore_link._link_ties`）。
- **和弦按声部接延音**：延音标记可以是布尔（每个声部）或一组弦号。TAB 上省写的延音声部，符头高度和五线谱弧线都对得上时从前一个音补回，MusicXML 按声部写延音（`tabscore_link._link_ties` / `ScoreNote.tied_in` / `tied_out`）。
- **粗体字的节奏与 TAB 弧线/滑出**：斜杆脚不算圆头、粗双符尾不当符头、还原号不当休止（`rhythm._knobs` / `_drop_flag_heads` / `_rests`）；TAB 弧线覆盖数字上下（`tab_marks._arcs`）、托在弦线下（`_slung_ties`）与符干顶上（`_stem_arcs`）；离数字稍远的滑出斜线由 `tab_marks.loose_exits` 按帧投票加清洗图认。
- **拍号里的符干与还原号方框**：从谱表正中连到谱表外的一列墨是符干不当拍号（`tabrhythm._stem_through`）；左竖往上、右竖往下都细细伸出的还原号方框不当符头（`rhythm_heads._accidental_box`）。
- **跨小节延音弧**：压住拍号的延音弧先跟踪擦掉再重读（`tabrhythm._without_ties`）；弧线末端、符尾、弦线旁的附点不当滑音（`_Glyph.stray`）。
- **播放光标、固定谱头与朝下装饰音**：贯穿五线谱和 TAB 的竖线读前按邻列补掉（`tabscore._without_cursor`）；固定谱头盖住开头时缺的时值补在小节前面（`tabscore._sticky_clef`）；朝下的装饰音转半圈按朝上的小符头量（`Event.small`）。
- **临时换拍**：读到的拍号没变、时值却是另一种拍号，而下一小节又印了原拍号时，这一小节按时值算（`tabscore_meter._settle_meters`）。
- **误读拍号否决**：读到的新拍号后面多数有音小节仍是旧拍号、紧跟的也不是新拍号时不换拍（`tabscore_meter._meter_outvoted`）。
- **缺小节提醒**：小节号断档时列在 `tab_issues` 最前，不自动补（合并休止占号和误读号除外）。
- **截图谱不白丢**：截图谱生成后，读 TAB 或导出失败只记 `error` / `export_error`，作业不算失败；命令行仍返回退出码 1。

---

## 4. 文件与产物结构

```text
jobs/<id>/
├── manifest.json              # 作业元数据与产物索引
├── measures.json              # 小节库：坐标、谱线参数、序号置信度
├── measures/
│   ├── 0001.png               # 清洗重绘后的小节图
│   ├── 0001_raw.png           # 最佳参考原图（另有 raw1... 等辅助投票帧）
│   ├── prefix.png             # 行首前缀图（谱号、调弦字母）
│   └── tempo.png              # 第一小节上沿的速度条（旧作业没有）
├── score.pdf                  # 截图清洗拼接 PDF
├── score.musicxml             # 识别出的五线谱 + TAB
├── score.gp / .gpx / .gp5     # Guitar Pro 文件（重导时旧文件改名保留：score.<修改时间>.gp）
└── tab_issues.json / .txt     # 可疑小节清单（含导出自检、符头和 TAB 交叉核对的提醒）；顶部列整首提醒（估算速度、缺小节）；review --job 按需拼核对图到 review/
```

---

## 5. 常用命令

```powershell
# 1. 基础转换
python -m video2score run --source "<视频链接/BV号/本地文件>" [--instrument bass|guitar] [--export pdf,gp,gp5]

# 2. 启动本地 Web 界面
python -m video2score app [--port 17865] [--no-browser]
# 打包版启动时查 GitHub 最新发布（app/update.py），顶栏“检查更新”可手动再查；页面上点“更新并重启”：下载本平台包（没下完的 .part 下次按 Range 续传，服务器不认就整包重下）、核对 sha256、由新包程序换掉程序文件（data/ 不动）后重开。从源码运行只提示拉取新代码
# 详情页：识别摘要（调弦、调号、速度、拍号、小节数、乐器）、改曲名原唱（存进 manifest 的 title/artist，MusicXML 抬头同步改，PDF 后台重排）、“重新识别”（同 tab 命令，导出原有格式）；提醒按严重度筛选并分“要核对”和“已自动修正，可略看”两组，支持已核对勾选、前后小节对比、时间戳跳转与估算速度修正；失败或中断的作业可“重试”，成功后旧作业进回收站
# 界面转完后删掉作业里下载的视频（download/）；老作业的可在“我的谱”点“清理视频缓存”移进回收站。命令行和 bench 不删

# 3. 对已有作业重新排版 PDF（无需重新下载视频）
python -m video2score pdf --job <job_id> [--link "<原视频链接>"]

# 4. 对已有作业单独重跑 TAB 识别
python -m video2score tab --job <job_id> [--export gp,pdf]

# 5. 多格式导出
python -m video2score export --job <job_id> --to gp,gpx,gp5,pdf [--out <输出目录>]

# 6. 回归与基准测试（测试和素材仅在开发者本地）
python -m unittest discover -s tests
python -m video2score.bench
python -m video2score bench-pdf [--rerun] [--jobs=N] [--pdf]
python -m video2score bench-pdf --rerun --jobs=6 --against <基线.json>   # 和基线逐首比，有退步返回非零
python -m video2score bench-pdf --snapshot <作业目录> --out <基线.json>  # 拿已有作业存一份基线
```
