# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""The token counts the script table's measured rates come from.

Measured 2026-12-06 on Bedrock (us-west-2) over Wikipedia text (the
"Moon" and "Sun" articles, first 12,000 characters each; Odia, Dhivehi and
Aramaic also "Earth"; the revision ids are in the measurement's manifest)
cut into 2,000-character windows with at least 200 characters of the
window's script. Each tokenizer's count of a window:

- ``claude``: Claude Haiku 5.5 Converse ``usage.inputTokens`` of the window
  as the one user message with ``maxTokens`` 1, less the same call's count
  for "a" (the message template) plus one;
- ``titan``: Titan Text Embeddings v2 ``inputTextTokenCount``;
- ``cohere``: Cohere Embed v4 ``x-amzn-bedrock-input-token-count``.

A row records no text: the window's characters of its script, what its
other characters (spaces, digits, punctuation, Latin names) cost in the
estimate's twelfths of a token, and the three counts. A script's rate
(``Script.chars_per_token``) is the fewest whole twelfths per character of
its script that put every window's estimate at or over every count:
``tests/unit/test_script_token_rates.py`` checks it.
"""

from __future__ import annotations

from typing import NamedTuple


class _Window(NamedTuple):
    script: str
    language: str
    script_chars: int
    other_units: int
    claude: int
    titan: int
    cohere: int


TOKENIZERS = ("claude", "titan", "cohere")

WINDOWS: tuple[_Window, ...] = (
    _Window("ethiopic", "am", 1394, 1843, 2375, 4239, 2416),
    _Window("ethiopic", "am", 1564, 1308, 2621, 4710, 2554),
    _Window("ethiopic", "am", 720, 642, 1185, 2183, 1169),
    _Window("bengali", "bn", 1619, 1258, 1910, 2572, 2215),
    _Window("bengali", "bn", 1543, 1481, 1795, 2410, 2074),
    _Window("bengali", "bn", 1617, 1239, 1824, 2480, 2163),
    _Window("bengali", "bn", 1620, 1215, 1750, 2434, 2134),
    _Window("bengali", "bn", 1634, 1168, 1786, 2453, 2128),
    _Window("bengali", "bn", 1605, 1285, 1777, 2472, 2133),
    _Window("bengali", "bn", 1601, 1282, 1804, 2484, 2192),
    _Window("bengali", "bn", 1450, 1794, 1715, 2272, 1980),
    _Window("bengali", "bn", 1618, 1226, 1825, 2506, 2164),
    _Window("bengali", "bn", 1624, 1213, 1787, 2469, 2153),
    _Window("bengali", "bn", 1629, 1188, 1798, 2484, 2187),
    _Window("bengali", "bn", 1637, 1174, 1788, 2429, 2156),
    _Window("tibetan", "bo", 773, 339, 1131, 1659, 1132),
    _Window("tibetan", "bo", 733, 345, 1077, 1582, 1085),
    _Window("gujarati", "gu", 966, 702, 1217, 1993, 1765),
    _Window("gujarati", "gu", 1545, 1370, 1907, 3208, 2885),
    _Window("gujarati", "gu", 1576, 1272, 1922, 3249, 2896),
    _Window("gujarati", "gu", 1590, 1230, 1886, 3258, 2904),
    _Window("gujarati", "gu", 1603, 1191, 1849, 3268, 2918),
    _Window("gujarati", "gu", 1596, 1212, 1841, 3261, 2939),
    _Window("gujarati", "gu", 1607, 1179, 1812, 3276, 2944),
    _Window("armenian", "hy", 1672, 984, 1325, 3653, 1991),
    _Window("armenian", "hy", 1658, 1026, 1284, 3617, 1972),
    _Window("armenian", "hy", 1671, 987, 1280, 3650, 1985),
    _Window("armenian", "hy", 1633, 1101, 1336, 3592, 1976),
    _Window("armenian", "hy", 1637, 1089, 1311, 3599, 1968),
    _Window("armenian", "hy", 1665, 1005, 1290, 3642, 1988),
    _Window("armenian", "hy", 1578, 1266, 1393, 3518, 1970),
    _Window("armenian", "hy", 1599, 1203, 1352, 3553, 1974),
    _Window("armenian", "hy", 1664, 1008, 1305, 3635, 1985),
    _Window("armenian", "hy", 760, 4638, 1229, 2202, 1435),
    _Window("georgian", "ka", 1616, 1152, 1418, 3559, 1971),
    _Window("georgian", "ka", 1602, 1194, 1437, 3546, 1967),
    _Window("georgian", "ka", 1548, 1356, 1430, 3461, 1958),
    _Window("georgian", "ka", 1511, 1467, 1468, 3442, 1935),
    _Window("georgian", "ka", 1675, 975, 1394, 3636, 1968),
    _Window("georgian", "ka", 1681, 957, 1423, 3653, 2001),
    _Window("georgian", "ka", 1605, 1185, 1430, 3559, 1984),
    _Window("georgian", "ka", 1637, 1089, 1421, 3584, 1984),
    _Window("georgian", "ka", 1657, 1029, 1431, 3626, 1976),
    _Window("georgian", "ka", 1645, 1065, 1448, 3605, 1976),
    _Window("georgian", "ka", 1602, 1194, 1401, 3550, 1983),
    _Window("georgian", "ka", 1680, 960, 1407, 3661, 1988),
    _Window("khmer", "km", 1884, 348, 2202, 3236, 2430),
    _Window("khmer", "km", 1916, 252, 2196, 3209, 2409),
    _Window("khmer", "km", 1885, 345, 2231, 3283, 2456),
    _Window("khmer", "km", 1880, 390, 2216, 3244, 2428),
    _Window("khmer", "km", 1787, 396, 2131, 3100, 2356),
    _Window("khmer", "km", 1918, 246, 2198, 3199, 2421),
    _Window("khmer", "km", 1953, 141, 2206, 3319, 2485),
    _Window("khmer", "km", 1705, 885, 2103, 3000, 2279),
    _Window("khmer", "km", 1712, 864, 2092, 3036, 2321),
    _Window("khmer", "km", 1771, 687, 2165, 3065, 2364),
    _Window("khmer", "km", 1849, 453, 2147, 3161, 2347),
    _Window("kannada", "kn", 1642, 1074, 3444, 3390, 2694),
    _Window("kannada", "kn", 1705, 885, 3500, 3472, 2780),
    _Window("kannada", "kn", 1682, 954, 3518, 3438, 2768),
    _Window("kannada", "kn", 1684, 948, 3482, 3442, 2720),
    _Window("kannada", "kn", 1700, 900, 3558, 3481, 2784),
    _Window("kannada", "kn", 1704, 888, 3504, 3476, 2756),
    _Window("kannada", "kn", 1680, 960, 3450, 3438, 2725),
    _Window("kannada", "kn", 1671, 987, 3431, 3437, 2730),
    _Window("kannada", "kn", 1729, 813, 3487, 3523, 2776),
    _Window("kannada", "kn", 1591, 1277, 3439, 3321, 2703),
    _Window("kannada", "kn", 1638, 1086, 3398, 3385, 2700),
    _Window("kannada", "kn", 1566, 1302, 3366, 3298, 2656),
    _Window("lao", "lo", 360, 66, 529, 788, 479),
    _Window("lao", "lo", 1027, 492, 1583, 2316, 1434),
    _Window("malayalam", "ml", 1663, 1011, 2298, 3155, 2641),
    _Window("malayalam", "ml", 1687, 939, 2234, 3122, 2589),
    _Window("malayalam", "ml", 1700, 900, 2295, 3158, 2635),
    _Window("malayalam", "ml", 1703, 891, 2249, 3181, 2575),
    _Window("malayalam", "ml", 1635, 1095, 2217, 3070, 2528),
    _Window("malayalam", "ml", 1758, 726, 2300, 3199, 2638),
    _Window("malayalam", "ml", 1710, 870, 2308, 3160, 2643),
    _Window("malayalam", "ml", 1729, 813, 2288, 3202, 2676),
    _Window("malayalam", "ml", 1745, 765, 2274, 3212, 2620),
    _Window("malayalam", "ml", 1688, 936, 2235, 3140, 2624),
    _Window("malayalam", "ml", 1692, 958, 2195, 3171, 2647),
    _Window("malayalam", "ml", 1711, 867, 2180, 3208, 2672),
    _Window("myanmar", "my", 1684, 948, 2196, 3639, 2842),
    _Window("myanmar", "my", 1736, 792, 2075, 3699, 2905),
    _Window("myanmar", "my", 1795, 615, 2251, 3880, 2996),
    _Window("myanmar", "my", 1829, 513, 2160, 3881, 3017),
    _Window("myanmar", "my", 1836, 492, 2164, 3884, 3018),
    _Window("myanmar", "my", 1825, 525, 2171, 3872, 3014),
    _Window("myanmar", "my", 1828, 516, 2099, 3843, 3003),
    _Window("myanmar", "my", 1758, 726, 2096, 3745, 2894),
    _Window("myanmar", "my", 1635, 1095, 1998, 3496, 2747),
    _Window("myanmar", "my", 1763, 711, 2146, 3768, 2921),
    _Window("myanmar", "my", 1752, 744, 2105, 3712, 2913),
    _Window("myanmar", "my", 1671, 987, 2085, 3557, 2767),
    _Window("gurmukhi", "pa", 1467, 1739, 3871, 3079, 2861),
    _Window("gurmukhi", "pa", 1493, 1626, 3954, 3111, 2895),
    _Window("gurmukhi", "pa", 1489, 1663, 3928, 3092, 2862),
    _Window("gurmukhi", "pa", 1534, 1533, 3966, 3155, 2898),
    _Window("gurmukhi", "pa", 1526, 1537, 3971, 3151, 2914),
    _Window("gurmukhi", "pa", 809, 3360, 2503, 1952, 1861),
    _Window("sinhala", "si", 1534, 1398, 1942, 3506, 2891),
    _Window("sinhala", "si", 1514, 1458, 1927, 3478, 2859),
    _Window("sinhala", "si", 1494, 1518, 1957, 3426, 2805),
    _Window("sinhala", "si", 1608, 1176, 1964, 3600, 2875),
    _Window("sinhala", "si", 1611, 1167, 1994, 3608, 2861),
    _Window("sinhala", "si", 1513, 1461, 1898, 3438, 2834),
    _Window("sinhala", "si", 1537, 1389, 1952, 3498, 2843),
    _Window("sinhala", "si", 1569, 1293, 1927, 3549, 2834),
    _Window("sinhala", "si", 1537, 1389, 1910, 3481, 2804),
    _Window("sinhala", "si", 1538, 1386, 1899, 3497, 2822),
    _Window("sinhala", "si", 1576, 1272, 1919, 3550, 2850),
    _Window("sinhala", "si", 1492, 1524, 1938, 3408, 2795),
    _Window("tamil", "ta", 1697, 909, 1622, 2669, 2183),
    _Window("tamil", "ta", 1675, 975, 1660, 2560, 2141),
    _Window("tamil", "ta", 1713, 861, 1636, 2612, 2149),
    _Window("tamil", "ta", 1194, 729, 1138, 1879, 1546),
    _Window("tamil", "ta", 1684, 948, 1647, 2617, 2142),
    _Window("tamil", "ta", 1683, 951, 1613, 2633, 2144),
    _Window("tamil", "ta", 1716, 852, 1644, 2640, 2154),
    _Window("tamil", "ta", 1637, 1089, 1640, 2562, 2092),
    _Window("tamil", "ta", 1611, 1167, 1657, 2581, 2071),
    _Window("tamil", "ta", 1680, 960, 1673, 2651, 2145),
    _Window("telugu", "te", 1626, 1122, 1754, 3346, 2865),
    _Window("telugu", "te", 1638, 1086, 1723, 3356, 2884),
    _Window("telugu", "te", 1602, 1194, 1763, 3317, 2888),
    _Window("telugu", "te", 1641, 1077, 1807, 3371, 2877),
    _Window("telugu", "te", 1355, 1041, 1535, 2819, 2443),
    _Window("oriya", "or", 1613, 1336, 3191, 4937, 3955),
    _Window("oriya", "or", 1515, 1605, 3090, 4689, 3814),
    _Window("oriya", "or", 1582, 1434, 3143, 4871, 3859),
    _Window("oriya", "or", 999, 3118, 2344, 3277, 2706),
    _Window("oriya", "or", 1556, 1447, 3044, 4741, 3799),
    _Window("oriya", "or", 581, 4307, 1734, 2121, 1825),
    _Window("oriya", "or", 1593, 1391, 3118, 4845, 3942),
    _Window("oriya", "or", 777, 695, 1527, 2364, 1924),
    _Window("thaana", "dv", 1704, 891, 2087, 3683, 3464),
    _Window("thaana", "dv", 327, 132, 353, 698, 647),
    _Window("syriac", "arc", 300, 632, 805, 696, 415),
)


class _SymbolWindow(NamedTuple):
    text: str
    symbol_chars: int
    other_units: int
    claude: int
    titan: int
    cohere: int


# Symbols of no script (Unicode category S outside ASCII and the table:
# emoji, math operators, shapes), measured 2026-12-17 the same way as
# WINDOWS on 2,000-character windows of a repeated line (the ``text``),
# ``other_units`` at the estimate's rates before the symbol rate. A window
# counts when symbols are at least half its characters, so the rest's
# mis-estimate does not pass for theirs; ``SYMBOL_CHARS_PER_TOKEN`` is the
# fewest twelfths per symbol that put each at or over all three counts.
SYMBOL_WINDOWS: tuple[_SymbolWindow, ...] = (
    _SymbolWindow(
        "😀😂🥹 😍🤔😴 😭😡👍 👎👏🙏 💪🎉🎂 🎁🚀✈ 🚗🏠🌍 🌧🔥💧 ⚡🍎🍕 ☕🍺⚽ 🏆📱💻 📈📉📌 "
        "📎✅❌ ⚠❓💡 🔒🔑🛒 💰💳📦 🚚🏭🧪 🧬🩺💊 🐶🐱🌸 🌲⭐🌙 ",
        1500,
        1500,
        4449,
        3953,
        2351,
    ),
    _SymbolWindow(
        "👨‍👩‍👧 👩🏽‍💻 🧑🏻‍🔬 👍🏾 🏳️‍🌈 🇰🇷 🇯🇵 🇺🇸 ❤️ ✌️ ",
        1077,
        7971,
        4151,
        3543,
        2462,
    ),
    _SymbolWindow("∑∫∂√∞≈≠≤≥ ", 1800, 600, 3798, 3602, 2000),
    _SymbolWindow(
        "■ □ ▲ △ ● ○ ★ ☆ ◆ ◇ ✓ ✗ ┌──┬──┐ │ a│ b│ ├──┼──┤ └──┴──┘ ▶ ◀ ♠ ♣ ♥ ♦ ☀ ☁ ☂ ♪ ♫ ⌘ "
        "⌥ ⏎ ",
        1192,
        2424,
        3155,
        1807,
        1638,
    ),
)
