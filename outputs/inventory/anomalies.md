# 数据例外明细

## `info.isTest=false` 但本地无目录

- `_id`: `5db942b96160d82dc0c4a41b`
- 曲名：1949
- 曲师：SLAM
- 谱师：Check Mate
- Ranked：false
- `info.shortId`: `s2460`
- chart：`5db942b96160d82dc0c4a415`, `5db942b96160d82dc0c4a416`
- `set_raw` 中找不到对应歌曲目录。

## 正常资源命名规则的 3 个例外

### iLLness LiLin

- `_id`: `5ce93ccdb9ced61d13367add`
- 目录：`F:\dym\set_raw\5ce93ccdb9ced61d13367add`
- 实际文件：
  - `5ce93ccdb9ced61d13367ad5.xml`
  - `5ce93ccdb9ced61d13367addc.jpg`
  - `5ce93ccdb9ced61d13367addm.mp3`

### Revival of Kalpa

- `_id`: `5fb6f1bd2496ed90dd82446e`
- 目录：`F:\dym\set_raw\5fb6f1bd2496ed90dd82446e`
- 实际文件：
  - `5fb6f1bd2496ed90dd824465.xml`

### 嬢王

- `_id`: `668f4cb9cf41b443ea4688c6`
- 目录：`F:\dym\set_raw\668f4cb9cf41b443ea4688c6`
- 实际文件：
  - `668f4cb9cf41b443ea4688c5.xml`
  - `668f4cb9cf41b443ea4688c6c.jpg`
  - `668f4cb9cf41b443ea4688c6m.mp3`
  - `668f4cb9cf41b443ea4688c6p.mp3old`

## Unranked 但 `rValue > 0`

- 歌曲：Alea jacta est! (`60981ae0d83a486d824937d7`)
- 谱面：`60981ae0d83a486d824937d5`，GIGA 15
- `isRanked=false`，`rValue=11.3`
- 文件：`F:\dym\set_raw\60981ae0d83a486d824937d7\60981ae0d83a486d824937d5.xml`

## XML 结构验证例外

| 谱面 | CID | 错误 | 文件 |
|---|---|---|---|
| One Room Sugar Life [HARD 10] | `5ca2bf44663e3c537563c053` | xml_parse_error:no element found: line 1, column 0 | `F:\dym\set_raw\5ca2bf44663e3c537563c055\5ca2bf44663e3c537563c053.xml` |
| Annihilator [MEGA 14] | `5eecde01fe43236369fc9734` | xml_parse_error:no element found: line 1, column 0 | `F:\dym\set_raw\5eecde01fe43236369fc973e\5eecde01fe43236369fc9734.xml` |
| Upshift [HARD 11] | `5f91c832b5f5e80c35cfde63` | xml_parse_error:no element found: line 1, column 0 | `F:\dym\set_raw\5f91c832b5f5e80c35cfde6b\5f91c832b5f5e80c35cfde63.xml` |
| Spontaneous Me [NORMAL 5] | `61f286f9549c600926ddb322` | xml_parse_error:no element found: line 1, column 0 | `F:\dym\set_raw\61f286f9549c600926ddb325\61f286f9549c600926ddb322.xml` |
| travel begins [GIGA 14] | `63934bf01ed5aeed0efa9ee5` | xml_parse_error:no element found: line 1, column 0 | `F:\dym\set_raw\63934bf01ed5aeed0efa9eeb\63934bf01ed5aeed0efa9ee5.xml` |
| Pentiment [GIGA 15] | `63934c0a1ed5aeed0efa9ee5` | xml_parse_error:no element found: line 1, column 0 | `F:\dym\set_raw\63934c0a1ed5aeed0efa9eef\63934c0a1ed5aeed0efa9ee5.xml` |
| Möbius [MEGA 15] | `63934c731ed5aeed0efa9f04` | xml_parse_error:no element found: line 1, column 0 | `F:\dym\set_raw\63934c731ed5aeed0efa9f00\63934c731ed5aeed0efa9f04.xml` |
| -SURREALISM- [GIGA 14] | `63a5cf15c630f7dce7caa9b5` | xml_parse_error:not well-formed (invalid token): line 1, column 0 | `F:\dym\set_raw\63a5cf15c630f7dce7caa9bd\63a5cf15c630f7dce7caa9b5.xml` |
| endtime [CASUAL 13] | `63a5cf25c630f7dce7caa9b1` | xml_parse_error:not well-formed (invalid token): line 1, column 0 | `F:\dym\set_raw\63a5cf25c630f7dce7caa9be\63a5cf25c630f7dce7caa9b1.xml` |
| Deity Quest (2021 ReEdit) [CASUAL 12] | `63a5cf29c630f7dce7caa9b1` | xml_parse_error:not well-formed (invalid token): line 1, column 0 | `F:\dym\set_raw\63a5cf29c630f7dce7caa9bf\63a5cf29c630f7dce7caa9b1.xml` |
| Axium Crisis [CASUAL 14] | `63a5cf31c630f7dce7caa9c1` | xml_parse_error:not well-formed (invalid token): line 1, column 0 | `F:\dym\set_raw\63a5cf31c630f7dce7caa9c0\63a5cf31c630f7dce7caa9c1.xml` |
| snooze [CASUAL 4] | `63a5cf36c630f7dce7caa9c1` | xml_parse_error:not well-formed (invalid token): line 1, column 0 | `F:\dym\set_raw\63a5cf36c630f7dce7caa9c1\63a5cf36c630f7dce7caa9c1.xml` |
| snooze [HARD 11] | `63a5cf36c630f7dce7caa9c3` | xml_parse_error:not well-formed (invalid token): line 1, column 0 | `F:\dym\set_raw\63a5cf36c630f7dce7caa9c1\63a5cf36c630f7dce7caa9c3.xml` |
| snooze [GIGA 15] | `63a5cf36c630f7dce7caa9c5` | xml_parse_error:not well-formed (invalid token): line 1, column 0 | `F:\dym\set_raw\63a5cf36c630f7dce7caa9c1\63a5cf36c630f7dce7caa9c5.xml` |
| Inferno City - インフェルノシティ - [GIGA 15] | `63a5cf64c630f7dce7caa9c5` | xml_parse_error:not well-formed (invalid token): line 1, column 0 | `F:\dym\set_raw\63a5cf64c630f7dce7caa9c6\63a5cf64c630f7dce7caa9c5.xml` |
| Disappearing Act [HARD 11] | `644fe0c27f29b8ec2578fcf3` | xml_parse_error:not well-formed (invalid token): line 1, column 0 | `F:\dym\set_raw\644fe0c27f29b8ec2578fcfa\644fe0c27f29b8ec2578fcf3.xml` |
| 終わりの少女 [MEGA 13] | `6472d6ee7f29b8ec2578ff74` | xml_parse_error:not well-formed (invalid token): line 1, column 0 | `F:\dym\set_raw\6472d6ee7f29b8ec2578ff70\6472d6ee7f29b8ec2578ff74.xml` |
| You Are the Miserable [GIGA 15] | `64fc38cd018e7a976ed71d25` | xml_parse_error:no element found: line 1, column 0 | `F:\dym\set_raw\64fc38cd018e7a976ed71d27\64fc38cd018e7a976ed71d25.xml` |
| The Show's Over [GIGA 14] | `65506393018e7a976ed720f5` | xml_parse_error:no element found: line 1, column 0 | `F:\dym\set_raw\65506393018e7a976ed720f6\65506393018e7a976ed720f5.xml` |
| βlαnoir [GIGA 15] | `65707af8018e7a976ed723e5` | xml_parse_error:no element found: line 1, column 0 | `F:\dym\set_raw\65707af8018e7a976ed723ec\65707af8018e7a976ed723e5.xml` |
| 恋ひ恋ふ縁 [HARD 9] | `65707cb3018e7a976ed723f3` | xml_parse_error:no element found: line 1, column 0 | `F:\dym\set_raw\65707cb3018e7a976ed723f6\65707cb3018e7a976ed723f3.xml` |
| Haunted Dance [MEGA 14] | `6570996e018e7a976ed72414` | xml_parse_error:no element found: line 1, column 0 | `F:\dym\set_raw\6570996e018e7a976ed7241b\6570996e018e7a976ed72414.xml` |
| Fine Logic(Full ver.) [GIGA 14] | `6571fa0f018e7a976ed72455` | xml_parse_error:no element found: line 1, column 0 | `F:\dym\set_raw\6571fa0f018e7a976ed7245c\6571fa0f018e7a976ed72455.xml` |
| Volcano [GIGA 15] | `6571fabc018e7a976ed72465` | xml_parse_error:no element found: line 1, column 0 | `F:\dym\set_raw\6571fabc018e7a976ed72465\6571fabc018e7a976ed72465.xml` |
| 你好，陌生人 [CASUAL 1] | `65a8e4ae601a40b274210b91` | xml_parse_error:no element found: line 1, column 0 | `F:\dym\set_raw\65a8e4ae601a40b274210b9c\65a8e4ae601a40b274210b91.xml` |
| Nyarlathotep's Dreamland(DWC ver.) [GIGA 15] | `66bcbaefd4c55804b12fa4b5` | xml_parse_error:no element found: line 1, column 0 | `F:\dym\set_raw\66bcbaefd4c55804b12fa4b4\66bcbaefd4c55804b12fa4b5.xml` |

## 可统计但需保留的 XML 警告

| 谱面 | CID | 警告 | 文件 |
|---|---|---|---|
| 無人区-Vacuum Track#ADD8E6- [GIGA 15] | `5c966fe9ec41aa750fc85875` | repaired_incorrect_utf16_declaration | `F:\dym\set_raw\5c966fe9ec41aa750fc85870\5c966fe9ec41aa750fc85875.xml` |
| Cross†Soul [MEGA 14] | `5ca21e5a1e15b6287127c1a4` | repaired_incorrect_utf16_declaration | `F:\dym\set_raw\5ca21e5a1e15b6287127c1a8\5ca21e5a1e15b6287127c1a4.xml` |
| 神威 [MEGA 14] | `5d1b3d8dcb243f6212e96274` | front:broken_hold_sub_link;front:orphan_or_unreferenced_sub;global_hold_sub_count_mismatch | `F:\dym\set_raw\5d1b3d8dcb243f6212e9627c\5d1b3d8dcb243f6212e96274.xml` |
| Parallel Retrogression [HARD 10] | `5d7a2b775c2cc369cc1d70f3` | global_hold_sub_count_mismatch;right:orphan_or_unreferenced_sub | `F:\dym\set_raw\5d7a2b775c2cc369cc1d70fc\5d7a2b775c2cc369cc1d70f3.xml` |
| Astrum [GIGA 15] | `64cf923880de2656d400fa65` | front:orphan_or_unreferenced_sub;global_hold_sub_count_mismatch | `F:\dym\set_raw\64cf923880de2656d400fa6d\64cf923880de2656d400fa65.xml` |
| CHAOS [GIGA 14] | `64cf98cb05620fefc068e845` | front:orphan_or_unreferenced_sub;global_hold_sub_count_mismatch | `F:\dym\set_raw\64cf98cb05620fefc068e842\64cf98cb05620fefc068e845.xml` |
| Viatores [HARD 9] | `64fc3829018e7a976ed71d13` | front:duplicate_note_id_within_side | `F:\dym\set_raw\64fc3829018e7a976ed71d1b\64fc3829018e7a976ed71d13.xml` |
| black bullet (parade ver.) [MEGA 11] | `65707f1e018e7a976ed72404` | front:broken_hold_sub_link;front:orphan_or_unreferenced_sub;global_hold_sub_count_mismatch | `F:\dym\set_raw\65707f1e018e7a976ed72401\65707f1e018e7a976ed72404.xml` |
| マキシマ先生の満開!!ヘヴンリー講座 [UNKNOWN] | `660961841c4cdd487f7a19e2` | front:broken_hold_sub_link;front:orphan_or_unreferenced_sub;global_hold_sub_count_mismatch | `F:\dym\set_raw\660961841c4cdd487f7a19ef\660961841c4cdd487f7a19e2.xml` |
| マキシマ先生の満開!!ヘヴンリー講座 [UNKNOWN] | `66097b251c4cdd487f7a19f2` | front:broken_hold_sub_link;front:orphan_or_unreferenced_sub;global_hold_sub_count_mismatch;left:broken_hold_sub_link;left:orphan_or_unreferenced_sub;right:broken_hold_sub_link;right:orphan_or_unreferenced_sub | `F:\dym\set_raw\66097b251c4cdd487f7a19f0\66097b251c4cdd487f7a19f2.xml` |
| GIMMICK [MEGA 14] | `6616ac80f0680b773ec07984` | front:orphan_or_unreferenced_sub;global_hold_sub_count_mismatch | `F:\dym\set_raw\6616ac80f0680b773ec0798c\6616ac80f0680b773ec07984.xml` |
| マキシマ先生の満開!!ヘヴンリー講座 [NORMAL 41] | `6616af9cf0680b773ec079a2` | front:broken_hold_sub_link;front:orphan_or_unreferenced_sub;global_hold_sub_count_mismatch;left:broken_hold_sub_link;left:orphan_or_unreferenced_sub;right:broken_hold_sub_link;right:orphan_or_unreferenced_sub | `F:\dym\set_raw\6616af9cf0680b773ec079a5\6616af9cf0680b773ec079a2.xml` |
| Speculation [GIGA 15] | `66252195f0680b773ec07ab5` | front:orphan_or_unreferenced_sub;global_hold_sub_count_mismatch | `F:\dym\set_raw\66252195f0680b773ec07ab8\66252195f0680b773ec07ab5.xml` |
| Speculation [GIGA 15] | `6625254df0680b773ec07ab5` | front:orphan_or_unreferenced_sub;global_hold_sub_count_mismatch | `F:\dym\set_raw\6625254df0680b773ec07ab9\6625254df0680b773ec07ab5.xml` |
| Speculation [GIGA 15] | `6625276ef0680b773ec07ab5` | front:orphan_or_unreferenced_sub;global_hold_sub_count_mismatch | `F:\dym\set_raw\6625276ef0680b773ec07aba\6625276ef0680b773ec07ab5.xml` |
| Nhelv [GIGA 15] | `68989d43c5615a0dbb143715` | global_hold_sub_count_mismatch;left:orphan_or_unreferenced_sub | `F:\dym\set_raw\68989d43c5615a0dbb143719\68989d43c5615a0dbb143715.xml` |
| Dress Up Street [GIGA 15] | `699dbc46c5615a0dbb1439e5` | front:broken_hold_sub_link;front:orphan_or_unreferenced_sub;global_hold_sub_count_mismatch;left:broken_hold_sub_link;left:orphan_or_unreferenced_sub;right:broken_hold_sub_link;right:orphan_or_unreferenced_sub | `F:\dym\set_raw\699dbc46c5615a0dbb1439ef\699dbc46c5615a0dbb1439e5.xml` |
| mining [GIGA 15] | `69a4696ec5615a0dbb143a05` | front:broken_hold_sub_link;front:orphan_or_unreferenced_sub;global_hold_sub_count_mismatch | `F:\dym\set_raw\69a4696ec5615a0dbb143a0a\69a4696ec5615a0dbb143a05.xml` |
| 好日子 [HARD 11] | `69c550e3c5615a0dbb143a53` | front:broken_hold_sub_link;front:orphan_or_unreferenced_sub;global_hold_sub_count_mismatch | `F:\dym\set_raw\69c550e3c5615a0dbb143a55\69c550e3c5615a0dbb143a53.xml` |
