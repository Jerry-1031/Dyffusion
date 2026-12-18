# `set_raw` 谱面物量统计

> 统计口径：`game_note_count = Tap + Chain + 2 × Hold`。Hold 的头尾各计一个 note；SUB 不再额外重复计数。
> 排名总体：XML 可解析且 note 类型可识别的全部 `set_raw` 谱面。HOLD/SUB 异常保留警告并继续按每个 HOLD 两个 note 统计。难度统计只使用成功关联 `list.xlsx` 的谱面。

## 总体

- 扫描 XML：4304
- 可用于本次统计：4278
- 成功关联元数据：4098
- 无元数据但 XML 可统计：180
- 未通过结构验证：26
- 可统计但带结构警告：19

## 各难度谱面数

| 难度 | 数量 |
|---|---:|
| CASUAL | 202 |
| NORMAL | 250 |
| HARD | 649 |
| MEGA | 1373 |
| GIGA | 1469 |
| TERA | 155 |

## 总物量最多前十

| # | 谱面 | CID | 总物量 | 正面 | 左面 | 右面 | 侧面 | 正侧比 |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | Alone [CASUAL 12] | `66fe714915c0df846c8c2291` | 70000 | 52524 | 8677 | 8799 | 17476 | 3.0055 |
| 2 | Xaleid◆scopiX [GIGA 20] | `689b5120c5615a0dbb143755` | 20000 | 12876 | 3495 | 3629 | 7124 | 1.8074 |
| 3 | ~ FINAL - ETA ~ [TERA 20] | `63ce73d9c630f7dce7caac16` | 15490 | 15490 | 0 | 0 | 0 | ∞ |
| 4 | ex9 [UNKNOWN] | `639345821ed5aeed0efa9eb6` | 13986 | 13986 | 0 | 0 | 0 | ∞ |
| 5 | exfinal [UNKNOWN] | `639345661ed5aeed0efa9eb6` | 13492 | 13492 | 0 | 0 | 0 | ∞ |
| 6 | Dynamix ULTIMATE Mash-UP！ [GIGA 16] | `675d237610dff71a84537d65` | 10000 | 7724 | 1229 | 1047 | 2276 | 3.3937 |
| 7 | The Spectre [NORMAL 9] | `66feac1e15c0df846c8c22b2` | 10000 | 7317 | 1135 | 1548 | 2683 | 2.7272 |
| 8 | Spin Eternally [TERA 18] | `6616ad0bf0680b773ec07996` | 10000 | 4449 | 2919 | 2632 | 5551 | 0.8015 |
| 9 | Spin Eternally [UNKNOWN] | `65ba2dba601a40b274210d06` | 10000 | 4449 | 2919 | 2632 | 5551 | 0.8015 |
| 10 | Final - Firmament Castle "Velier" - Final Certificate [TERA 0] | `64fc86f6018e7a976ed71d76` | 9715 | 9715 | 0 | 0 | 0 | ∞ |

## 总物量最少前十

| # | 谱面 | CID | 总物量 | 正面 | 左面 | 右面 | 侧面 | 正侧比 |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | きたさいたま2000 [CASUAL 2000] | `5e83f5540102b60ea4a12581` | 0 | 0 | 0 | 0 | 0 | - |
| 2 | BMS：不为所动 做更专业的自己 [CASUAL 1] | `63aaf049c630f7dce7caaa21` | 0 | 0 | 0 | 0 | 0 | - |
| 3 | 4'33'' [TERA 273] | `679b822710dff71a84537e96` | 0 | 0 | 0 | 0 | 0 | - |
| 4 | Just Hold on [CASUAL 14] | `5e845ceb0102b60ea4a15841` | 2 | 2 | 0 | 0 | 0 | ∞ |
| 5 | 四重ノーツ [CASUAL 4] | `5e0c4730dcf574b161e1bc71` | 4 | 4 | 0 | 0 | 0 | ∞ |
| 6 | 四重ノーツ [NORMAL 4] | `5e0c4730dcf574b161e1bc72` | 4 | 0 | 2 | 2 | 4 | 0.0000 |
| 7 | 四重ノーツ [HARD 4] | `5e0c4730dcf574b161e1bc73` | 4 | 4 | 0 | 0 | 0 | ∞ |
| 8 | S ↑ B ↓ [CASUAL 5] | `5e0620c4f0d2ee1c2b573ac1` | 5 | 5 | 0 | 0 | 0 | ∞ |
| 9 | Apocalypse (feat. Lucy) [CASUAL 1] | `61aa4164fc9008319b6137e1` | 7 | 3 | 2 | 2 | 4 | 0.7500 |
| 10 | S ↑ B ↓ [NORMAL 8] | `5e0620c4f0d2ee1c2b573ac2` | 8 | 8 | 0 | 0 | 0 | ∞ |

## 正面 note 最多前十

| # | 谱面 | CID | 总物量 | 正面 | 左面 | 右面 | 侧面 | 正侧比 |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | Alone [CASUAL 12] | `66fe714915c0df846c8c2291` | 70000 | 52524 | 8677 | 8799 | 17476 | 3.0055 |
| 2 | ~ FINAL - ETA ~ [TERA 20] | `63ce73d9c630f7dce7caac16` | 15490 | 15490 | 0 | 0 | 0 | ∞ |
| 3 | ex9 [UNKNOWN] | `639345821ed5aeed0efa9eb6` | 13986 | 13986 | 0 | 0 | 0 | ∞ |
| 4 | exfinal [UNKNOWN] | `639345661ed5aeed0efa9eb6` | 13492 | 13492 | 0 | 0 | 0 | ∞ |
| 5 | Xaleid◆scopiX [GIGA 20] | `689b5120c5615a0dbb143755` | 20000 | 12876 | 3495 | 3629 | 7124 | 1.8074 |
| 6 | Final - Firmament Castle "Velier" - Final Certificate [TERA 0] | `64fc86f6018e7a976ed71d76` | 9715 | 9715 | 0 | 0 | 0 | ∞ |
| 7 | zeta [UNKNOWN] | `639346561ed5aeed0efa9ed6` | 9621 | 9621 | 0 | 0 | 0 | ∞ |
| 8 | what [UNKNOWN] | `6393461d1ed5aeed0efa9ec6` | 9621 | 9621 | 0 | 0 | 0 | ∞ |
| 9 | zeta [UNKNOWN] | `6393452c1ed5aeed0efa9eb6` | 9621 | 9621 | 0 | 0 | 0 | ∞ |
| 10 | otto [UNKNOWN] | `639346431ed5aeed0efa9ed6` | 9081 | 9081 | 0 | 0 | 0 | ∞ |

## 正面 note 最少前十

| # | 谱面 | CID | 总物量 | 正面 | 左面 | 右面 | 侧面 | 正侧比 |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | きたさいたま2000 [CASUAL 2000] | `5e83f5540102b60ea4a12581` | 0 | 0 | 0 | 0 | 0 | - |
| 2 | BMS：不为所动 做更专业的自己 [CASUAL 1] | `63aaf049c630f7dce7caaa21` | 0 | 0 | 0 | 0 | 0 | - |
| 3 | 4'33'' [TERA 273] | `679b822710dff71a84537e96` | 0 | 0 | 0 | 0 | 0 | - |
| 4 | 四重ノーツ [NORMAL 4] | `5e0c4730dcf574b161e1bc72` | 4 | 0 | 2 | 2 | 4 | 0.0000 |
| 5 | S ↑ B ↓ [HARD 58] | `5e0620c4f0d2ee1c2b573ac3` | 58 | 0 | 25 | 33 | 58 | 0.0000 |
| 6 | gay [HARD 1] | `5e38280360231240c3334123` | 150 | 0 | 150 | 0 | 150 | 0.0000 |
| 7 | 你 钉 起 来 真 好 听 [NORMAL 6] | `5e4917bd345fffbb29beddd2` | 400 | 0 | 252 | 148 | 400 | 0.0000 |
| 8 | Minus 2 [HARD 9] | `66a11cdfcf41b443ea468a03` | 564 | 0 | 564 | 0 | 564 | 0.0000 |
| 9 | 灼熱Beach Side Bunny [MEGA 12] | `5d28b51bb7c376276a443824` | 667 | 0 | 667 | 0 | 667 | 0.0000 |
| 10 | Fallen(casual左侧，normal正面，hard右侧) [HARD 11] | `6a18a4adc5615a0dbb143c33` | 724 | 0 | 0 | 724 | 724 | 0.0000 |

## 侧面 note（左 + 右）最多前十

| # | 谱面 | CID | 总物量 | 正面 | 左面 | 右面 | 侧面 | 正侧比 |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | Alone [CASUAL 12] | `66fe714915c0df846c8c2291` | 70000 | 52524 | 8677 | 8799 | 17476 | 3.0055 |
| 2 | Xaleid◆scopiX [GIGA 20] | `689b5120c5615a0dbb143755` | 20000 | 12876 | 3495 | 3629 | 7124 | 1.8074 |
| 3 | Spin Eternally [TERA 18] | `6616ad0bf0680b773ec07996` | 10000 | 4449 | 2919 | 2632 | 5551 | 0.8015 |
| 4 | Spin Eternally [UNKNOWN] | `65ba2dba601a40b274210d06` | 10000 | 4449 | 2919 | 2632 | 5551 | 0.8015 |
| 5 | 死了都要爱 [GIGA 15] | `6a0a0c5fc5615a0dbb143b75` | 7531 | 2515 | 2666 | 2350 | 5016 | 0.5014 |
| 6 | Kattobi KEIRYU Rider [GIGA 14] | `644fe2c07f29b8ec2578fd05` | 5697 | 775 | 2436 | 2486 | 4922 | 0.1575 |
| 7 | title [CASUAL 0] | `639ef3a211b47bbd933fe8f1` | 9398 | 4732 | 2352 | 2314 | 4666 | 1.0141 |
| 8 | title [TERA 18] | `639ef3a211b47bbd933fe8f6` | 7754 | 3528 | 2110 | 2116 | 4226 | 0.8348 |
| 9 | Opium and Purple haze [MEGA 18] | `5f06054eff239117d5954b04` | 4158 | 174 | 1956 | 2028 | 3984 | 0.0437 |
| 10 | VIS::CRACKED [GIGA 15] | `5cff56cecb243f6212e7dfa5` | 5224 | 1533 | 1481 | 2210 | 3691 | 0.4153 |

## 侧面 note（左 + 右）最少前十

| # | 谱面 | CID | 总物量 | 正面 | 左面 | 右面 | 侧面 | 正侧比 |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | きたさいたま2000 [CASUAL 2000] | `5e83f5540102b60ea4a12581` | 0 | 0 | 0 | 0 | 0 | - |
| 2 | BMS：不为所动 做更专业的自己 [CASUAL 1] | `63aaf049c630f7dce7caaa21` | 0 | 0 | 0 | 0 | 0 | - |
| 3 | 4'33'' [TERA 273] | `679b822710dff71a84537e96` | 0 | 0 | 0 | 0 | 0 | - |
| 4 | Just Hold on [CASUAL 14] | `5e845ceb0102b60ea4a15841` | 2 | 2 | 0 | 0 | 0 | ∞ |
| 5 | 四重ノーツ [CASUAL 4] | `5e0c4730dcf574b161e1bc71` | 4 | 4 | 0 | 0 | 0 | ∞ |
| 6 | 四重ノーツ [HARD 4] | `5e0c4730dcf574b161e1bc73` | 4 | 4 | 0 | 0 | 0 | ∞ |
| 7 | S ↑ B ↓ [CASUAL 5] | `5e0620c4f0d2ee1c2b573ac1` | 5 | 5 | 0 | 0 | 0 | ∞ |
| 8 | S ↑ B ↓ [NORMAL 8] | `5e0620c4f0d2ee1c2b573ac2` | 8 | 8 | 0 | 0 | 0 | ∞ |
| 9 | Apocalypse (feat. Lucy) [NORMAL 2] | `61aa4164fc9008319b6137e2` | 100 | 100 | 0 | 0 | 0 | ∞ |
| 10 | Yee [CASUAL 1] | `64f9de9b018e7a976ed71d01` | 100 | 100 | 0 | 0 | 0 | ∞ |

## 正侧比最高前十

| # | 谱面 | CID | 总物量 | 正面 | 左面 | 右面 | 侧面 | 正侧比 |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | ~ FINAL - ETA ~ [TERA 20] | `63ce73d9c630f7dce7caac16` | 15490 | 15490 | 0 | 0 | 0 | ∞ |
| 2 | ex9 [UNKNOWN] | `639345821ed5aeed0efa9eb6` | 13986 | 13986 | 0 | 0 | 0 | ∞ |
| 3 | exfinal [UNKNOWN] | `639345661ed5aeed0efa9eb6` | 13492 | 13492 | 0 | 0 | 0 | ∞ |
| 4 | Final - Firmament Castle "Velier" - Final Certificate [TERA 0] | `64fc86f6018e7a976ed71d76` | 9715 | 9715 | 0 | 0 | 0 | ∞ |
| 5 | zeta [UNKNOWN] | `639346561ed5aeed0efa9ed6` | 9621 | 9621 | 0 | 0 | 0 | ∞ |
| 6 | what [UNKNOWN] | `6393461d1ed5aeed0efa9ec6` | 9621 | 9621 | 0 | 0 | 0 | ∞ |
| 7 | zeta [UNKNOWN] | `6393452c1ed5aeed0efa9eb6` | 9621 | 9621 | 0 | 0 | 0 | ∞ |
| 8 | otto [UNKNOWN] | `639346431ed5aeed0efa9ed6` | 9081 | 9081 | 0 | 0 | 0 | ∞ |
| 9 | 3rd Dan [TERA 3] | `66c0c0e3d4c55804b12fa4f6` | 8369 | 8369 | 0 | 0 | 0 | ∞ |
| 10 | Dan Wheelchair [GIGA 0] | `67aaf50e10dff71a84537f35` | 7780 | 7780 | 0 | 0 | 0 | ∞ |

## 正侧比最低前十

| # | 谱面 | CID | 总物量 | 正面 | 左面 | 右面 | 侧面 | 正侧比 |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | 四重ノーツ [NORMAL 4] | `5e0c4730dcf574b161e1bc72` | 4 | 0 | 2 | 2 | 4 | 0.0000 |
| 2 | S ↑ B ↓ [HARD 58] | `5e0620c4f0d2ee1c2b573ac3` | 58 | 0 | 25 | 33 | 58 | 0.0000 |
| 3 | gay [HARD 1] | `5e38280360231240c3334123` | 150 | 0 | 150 | 0 | 150 | 0.0000 |
| 4 | 你 钉 起 来 真 好 听 [NORMAL 6] | `5e4917bd345fffbb29beddd2` | 400 | 0 | 252 | 148 | 400 | 0.0000 |
| 5 | Minus 2 [HARD 9] | `66a11cdfcf41b443ea468a03` | 564 | 0 | 564 | 0 | 564 | 0.0000 |
| 6 | 灼熱Beach Side Bunny [MEGA 12] | `5d28b51bb7c376276a443824` | 667 | 0 | 667 | 0 | 667 | 0.0000 |
| 7 | Fallen(casual左侧，normal正面，hard右侧) [HARD 11] | `6a18a4adc5615a0dbb143c33` | 724 | 0 | 0 | 724 | 724 | 0.0000 |
| 8 | Fallen(casual左侧，normal正面，hard右侧) [CASUAL 11] | `6a18a4adc5615a0dbb143c31` | 885 | 0 | 885 | 0 | 885 | 0.0000 |
| 9 | Rainbow Night Sky Highway [UNKNOWN] | `6553907c018e7a976ed72135` | 940 | 0 | 473 | 467 | 940 | 0.0000 |
| 10 | Rainbow Night Sky Highway [GIGA 15] | `65707bba018e7a976ed723f5` | 940 | 0 | 473 | 467 | 940 | 0.0000 |

## 特殊谱面

### 纯正面谱面：74 张

| 谱面 | CID | 总物量 | Tap | Hold | Chain | 正面 | 侧面 |
|---|---|---:|---:|---:|---:|---:|---:|
| ~ FINAL - ETA ~ [TERA 20] | `63ce73d9c630f7dce7caac16` | 15490 | 15408 | 41 | 0 | 15490 | 0 |
| ex9 [UNKNOWN] | `639345821ed5aeed0efa9eb6` | 13986 | 13936 | 25 | 0 | 13986 | 0 |
| exfinal [UNKNOWN] | `639345661ed5aeed0efa9eb6` | 13492 | 13402 | 45 | 0 | 13492 | 0 |
| Final - Firmament Castle "Velier" - Final Certificate [TERA 0] | `64fc86f6018e7a976ed71d76` | 9715 | 7161 | 1277 | 0 | 9715 | 0 |
| zeta [UNKNOWN] | `6393452c1ed5aeed0efa9eb6` | 9621 | 8901 | 360 | 0 | 9621 | 0 |
| what [UNKNOWN] | `6393461d1ed5aeed0efa9ec6` | 9621 | 8901 | 360 | 0 | 9621 | 0 |
| zeta [UNKNOWN] | `639346561ed5aeed0efa9ed6` | 9621 | 8901 | 360 | 0 | 9621 | 0 |
| otto [UNKNOWN] | `639346431ed5aeed0efa9ed6` | 9081 | 8601 | 240 | 0 | 9081 | 0 |
| 3rd Dan [TERA 3] | `66c0c0e3d4c55804b12fa4f6` | 8369 | 5818 | 1221 | 109 | 8369 | 0 |
| Dan Wheelchair [GIGA 0] | `67aaf50e10dff71a84537f35` | 7780 | 5498 | 1099 | 84 | 7780 | 0 |

### 纯侧面谱面：11 张

| 谱面 | CID | 总物量 | Tap | Hold | Chain | 正面 | 侧面 |
|---|---|---:|---:|---:|---:|---:|---:|
| Startail [TERA 12] | `5e9682a495dff586e39f9796` | 2424 | 0 | 0 | 2424 | 0 | 2424 |
| Rainbow Night Sky Highway [UNKNOWN] | `6553907c018e7a976ed72135` | 940 | 810 | 65 | 0 | 0 | 940 |
| Rainbow Night Sky Highway [GIGA 15] | `65707bba018e7a976ed723f5` | 940 | 810 | 65 | 0 | 0 | 940 |
| Fallen(casual左侧，normal正面，hard右侧) [CASUAL 11] | `6a18a4adc5615a0dbb143c31` | 885 | 589 | 148 | 0 | 0 | 885 |
| Fallen(casual左侧，normal正面，hard右侧) [HARD 11] | `6a18a4adc5615a0dbb143c33` | 724 | 538 | 93 | 0 | 0 | 724 |
| 灼熱Beach Side Bunny [MEGA 12] | `5d28b51bb7c376276a443824` | 667 | 0 | 0 | 667 | 0 | 667 |
| Minus 2 [HARD 9] | `66a11cdfcf41b443ea468a03` | 564 | 0 | 0 | 564 | 0 | 564 |
| 你 钉 起 来 真 好 听 [NORMAL 6] | `5e4917bd345fffbb29beddd2` | 400 | 148 | 0 | 252 | 0 | 400 |
| gay [HARD 1] | `5e38280360231240c3334123` | 150 | 0 | 0 | 150 | 0 | 150 |
| S ↑ B ↓ [HARD 58] | `5e0620c4f0d2ee1c2b573ac3` | 58 | 0 | 0 | 58 | 0 | 58 |

### 没有 Tap 的谱面：28 张

| 谱面 | CID | 总物量 | Tap | Hold | Chain | 正面 | 侧面 |
|---|---|---:|---:|---:|---:|---:|---:|
| Kattobi KEIRYU Rider [GIGA 14] | `644fe2c07f29b8ec2578fd05` | 5697 | 0 | 4 | 5689 | 775 | 4922 |
| Startail [TERA 12] | `5e9682a495dff586e39f9796` | 2424 | 0 | 0 | 2424 | 0 | 2424 |
| Amigdarin [MEGA 14] | `63ce75a3c630f7dce7caac54` | 2310 | 0 | 1155 | 0 | 1754 | 556 |
| 当“神兽”遇见神兽（节选） [NORMAL 2023] | `63d3a928c630f7dce7caacb2` | 2023 | 0 | 214 | 1595 | 1171 | 852 |
| Amigdarin [HARD 11] | `63ce75a3c630f7dce7caac53` | 1892 | 0 | 946 | 0 | 1522 | 370 |
| Awayuki [GIGA 12] | `65c66a3b1c4cdd487f7a1585` | 790 | 0 | 0 | 790 | 366 | 424 |
| WE ARE HARDCORE [CASUAL 5] | `5e22eef1880d9a6f26075661` | 695 | 0 | 0 | 695 | 448 | 247 |
| In ruins [CASUAL 5] | `609a5297d83a486d8249d161` | 686 | 0 | 0 | 686 | 354 | 332 |
| 灼熱Beach Side Bunny [MEGA 12] | `5d28b51bb7c376276a443824` | 667 | 0 | 0 | 667 | 0 | 667 |
| Lost in qingqing [HARD 8] | `64fc3682018e7a976ed71d03` | 583 | 0 | 0 | 583 | 77 | 506 |

### 没有 Hold 的谱面：76 张

| 谱面 | CID | 总物量 | Tap | Hold | Chain | 正面 | 侧面 |
|---|---|---:|---:|---:|---:|---:|---:|
| title [CASUAL 0] | `639ef3a211b47bbd933fe8f1` | 9398 | 9398 | 0 | 0 | 4732 | 4666 |
| title [TERA 18] | `639ef3a211b47bbd933fe8f6` | 7754 | 7754 | 0 | 0 | 3528 | 4226 |
| 旋转鸡块 [GIGA 1] | `63ce760dc630f7dce7caac65` | 7676 | 7676 | 0 | 0 | 7676 | 0 |
| 젓가락 행진곡 [GIGA 1111] | `5d1ce786cb243f6212e97d45` | 7435 | 7435 | 0 | 0 | 7435 | 0 |
| title [NORMAL 1] | `639ef3a211b47bbd933fe8f2` | 7134 | 7134 | 0 | 0 | 7134 | 0 |
| Da Coconut Nut [CASUAL 0] | `5d219f10cb243f6212e9be21` | 5200 | 159 | 0 | 5041 | 4532 | 668 |
| Alice in 冷凍庫 [NORMAL 0] | `643b95517f29b8ec2578fbf2` | 3618 | 3618 | 0 | 0 | 3618 | 0 |
| title [GIGA 17] | `639ef3a211b47bbd933fe8f5` | 3527 | 3527 | 0 | 0 | 3527 | 0 |
| Celestial Exploring [TERA 19] | `63934b771ed5aeed0efa9ed6` | 2770 | 2743 | 0 | 27 | 2510 | 260 |
| 運命論 [TERA 24] | `5dc2cbd55db6ee3b87a127e6` | 2747 | 2188 | 0 | 559 | 2348 | 399 |

### 没有 Chain 的谱面：116 张

| 谱面 | CID | 总物量 | Tap | Hold | Chain | 正面 | 侧面 |
|---|---|---:|---:|---:|---:|---:|---:|
| ~ FINAL - ETA ~ [TERA 20] | `63ce73d9c630f7dce7caac16` | 15490 | 15408 | 41 | 0 | 15490 | 0 |
| ex9 [UNKNOWN] | `639345821ed5aeed0efa9eb6` | 13986 | 13936 | 25 | 0 | 13986 | 0 |
| exfinal [UNKNOWN] | `639345661ed5aeed0efa9eb6` | 13492 | 13402 | 45 | 0 | 13492 | 0 |
| Final - Firmament Castle "Velier" - Final Certificate [TERA 0] | `64fc86f6018e7a976ed71d76` | 9715 | 7161 | 1277 | 0 | 9715 | 0 |
| zeta [UNKNOWN] | `6393452c1ed5aeed0efa9eb6` | 9621 | 8901 | 360 | 0 | 9621 | 0 |
| what [UNKNOWN] | `6393461d1ed5aeed0efa9ec6` | 9621 | 8901 | 360 | 0 | 9621 | 0 |
| zeta [UNKNOWN] | `639346561ed5aeed0efa9ed6` | 9621 | 8901 | 360 | 0 | 9621 | 0 |
| title [CASUAL 0] | `639ef3a211b47bbd933fe8f1` | 9398 | 9398 | 0 | 0 | 4732 | 4666 |
| otto [UNKNOWN] | `639346431ed5aeed0efa9ed6` | 9081 | 8601 | 240 | 0 | 9081 | 0 |
| title [TERA 18] | `639ef3a211b47bbd933fe8f6` | 7754 | 7754 | 0 | 0 | 3528 | 4226 |
