---
title: "Joining Data in Excel Without Forgetting: VLOOKUP, HLOOKUP, INDEX, MATCH, and XLOOKUP"
lang: en
excerpt: "A practical guide for SQL and pandas users to master Excel's 5 core lookup functions with visual flowcharts and a live self-grading Superstore workbook."
takeaways:
  - "Excel joins work cell-by-cell from inside a destination cell rather than merging entire tables at once like SQL or pandas."
  - "INDEX + MATCH and XLOOKUP solve VLOOKUP's biggest traps by looking left, surviving column insertions, and handling missing keys cleanly."
  - "Practicing on a live self-grading dataset turns syntax memorization into muscle memory."
header:
  teaser: /assets/images/excel.jpg
comments: true
share: true
categories:
  - Data Analytics
tags:
  - excel
  - google sheets
  - data analysis
  - sql
  - pandas
---

Good evening everyone! Tonight in my free time, I was reviewing how I join and combine tables across different tools—specifically why writing a `LEFT JOIN` in SQL or `pd.merge()` in pandas feels completely natural, while doing the exact same lookup in Excel always makes me pause and second-guess the argument order.

When you spend most of your time working with relational tables or DataFrames, you think in **set-based operations**: take Table A, take Table B, match them on a key column, and produce a new table in one shot. Excel flips that mental model upside down. Instead of merging two tables at once, Excel forces you to stand inside **one single cell**, send a formula over to another table to fetch **one value**, and then drag that formula down across all your rows.

![SQL and pandas Bulk Merge vs Excel Cell-by-Cell Lookup](https://quickchart.io/graphviz?format=png&graph=digraph%20MentalModel%20%7B%20rankdir%3DLR%3B%20node%20%5Bshape%3Dbox%20style%3D%22rounded%2Cfilled%22%20fontname%3D%22Arial%22%20fontsize%3D12%5D%3B%20SQL%20%5Blabel%3D%22SQL%20%2F%20pandas%5CnBulk%20Table%20Merge%22%20fillcolor%3D%22%23002171%22%20fontcolor%3D%22white%22%5D%3B%20SQLOut%20%5Blabel%3D%22All%20Rows%20Joined%5Cnin%20One%20Step%22%20fillcolor%3D%22%23B9D9EB%22%20fontcolor%3D%22%23002171%22%5D%3B%20EX1%20%5Blabel%3D%22Excel%20Cell%20C2%5CnRegion%20%3D%20South%22%20fillcolor%3D%22%230857C3%22%20fontcolor%3D%22white%22%5D%3B%20EX2%20%5Blabel%3D%22Walk%20to%20People%20Table%5CnFind%20South%20-%3E%20Row%205%22%20fillcolor%3D%22%23307FE2%22%20fontcolor%3D%22white%22%5D%3B%20EX3%20%5Blabel%3D%22Return%20Cassandra%5Cn%26%20Drag%20Down%22%20fillcolor%3D%22%2371C5E8%22%20fontcolor%3D%22%23002171%22%5D%3B%20SQL%20-%3E%20SQLOut%3B%20EX1%20-%3E%20EX2%20-%3E%20EX3%3B%20%7D)

To make sure this sticks for good, I built an interactive, self-grading practice workbook using the classic **Sample - Superstore** dataset (`Orders`, `People`, `Returns`, `Shipping_Table`, `Discount_Matrix`, and `Commission_Rules`):

- **Open the Live Google Sheets Exercise Workbook:** [Excel & Sheets Lookup Mastery (Superstore)](https://docs.google.com/spreadsheets/d/14Kmj-TcMeFAy2-LfXGiUZ3SfqfLe_7yfsXlpSd-oQOM/edit?usp=sharing) *(Tip: Click **File → Make a copy** so you have your own private copy where the `Auto-Check` column turns green as you solve each prompt!)*

Since I need to record a lot of stuff so I can remember it properly, here are the **5 core lookup functions**, a visual decision map, and **15 hands-on exercises** you can practice right inside that spreadsheet.

![Excel Lookup Function Decision Map](https://quickchart.io/graphviz?format=png&graph=digraph%20Decision%20%7B%20rankdir%3DTB%3B%20node%20%5Bshape%3Dbox%20style%3D%22rounded%2Cfilled%22%20fontname%3D%22Arial%22%20fontsize%3D12%5D%3B%20Start%20%5Blabel%3D%22Need%20a%20Lookup%20in%20Excel%3F%22%20fillcolor%3D%22%23002171%22%20fontcolor%3D%22white%22%5D%3B%20Ver%20%5Blabel%3D%22Excel%20365%20%2F%202021%2B%20or%20Google%20Sheets%3F%22%20fillcolor%3D%22%230857C3%22%20fontcolor%3D%22white%22%5D%3B%20X%20%5Blabel%3D%22Use%20XLOOKUP%5Cn%28Left%2C%20Right%2C%20Up%2C%20Down%20%2B%20Fallback%29%22%20fillcolor%3D%22%2371C5E8%22%20fontcolor%3D%22%23002171%22%5D%3B%20Old%20%5Blabel%3D%22Older%20Excel%20%282019%20or%20earlier%29%22%20fillcolor%3D%22%23307FE2%22%20fontcolor%3D%22white%22%5D%3B%20Grid%20%5Blabel%3D%222D%20Grid%20%28Row%20%2B%20Col%29%3F%22%20fillcolor%3D%22%23B9D9EB%22%20fontcolor%3D%22%23002171%22%5D%3B%20IM2%20%5Blabel%3D%22INDEX%20%2B%202%20MATCHes%22%20fillcolor%3D%22%23EEF5FC%22%20fontcolor%3D%22%23002171%22%5D%3B%20Left%20%5Blabel%3D%22Answer%20is%20to%20the%20LEFT%3F%22%20fillcolor%3D%22%23B9D9EB%22%20fontcolor%3D%22%23002171%22%5D%3B%20IM1%20%5Blabel%3D%22INDEX%20%2B%20MATCH%22%20fillcolor%3D%22%23EEF5FC%22%20fontcolor%3D%22%23002171%22%5D%3B%20Horiz%20%5Blabel%3D%22Horizontal%20Header%20Row%3F%22%20fillcolor%3D%22%23B9D9EB%22%20fontcolor%3D%22%23002171%22%5D%3B%20H%20%5Blabel%3D%22HLOOKUP%22%20fillcolor%3D%22%23EEF5FC%22%20fontcolor%3D%22%23002171%22%5D%3B%20V%20%5Blabel%3D%22VLOOKUP%20%28Right%20Only%29%22%20fillcolor%3D%22%23EEF5FC%22%20fontcolor%3D%22%23002171%22%5D%3B%20Start%20-%3E%20Ver%3B%20Ver%20-%3E%20X%20%5Blabel%3D%22Yes%22%5D%3B%20Ver%20-%3E%20Old%20%5Blabel%3D%22No%22%5D%3B%20Old%20-%3E%20Grid%3B%20Grid%20-%3E%20IM2%20%5Blabel%3D%22Yes%22%5D%3B%20Grid%20-%3E%20Left%20%5Blabel%3D%22No%22%5D%3B%20Left%20-%3E%20IM1%20%5Blabel%3D%22Yes%22%5D%3B%20Left%20-%3E%20Horiz%20%5Blabel%3D%22No%22%5D%3B%20Horiz%20-%3E%20H%20%5Blabel%3D%22Yes%22%5D%3B%20Horiz%20-%3E%20V%20%5Blabel%3D%22No%22%5D%3B%20%7D)

---

## 1. VLOOKUP: Vertical Scan, Right-Only Pull 🔍

`VLOOKUP` stands for **Vertical Lookup**. It scans **down** the leftmost column of a table until it finds an exact match for your lookup key, then slides **to the right** on that same row to return a value from a specific column number.

**Extra Example:** Think of a printed language dictionary or a university exam roster sorted by Student ID on the far left. You run your finger down the left column until you find your ID, then slide straight across to the right to read your grade. You can never read backward to the left of the ID column.

![VLOOKUP Visual Flow Diagram](https://quickchart.io/graphviz?format=png&graph=digraph%20VlookupFlow%20%7B%20rankdir%3DLR%3B%20node%20%5Bshape%3Dbox%20style%3D%22rounded%2Cfilled%22%20fontname%3D%22Arial%22%20fontsize%3D12%5D%3B%20Key%20%5Blabel%3D%22Lookup%20Key%3A%5CnSouth%22%20fillcolor%3D%22%23002171%22%20fontcolor%3D%22white%22%5D%3B%20Col1%20%5Blabel%3D%22Col%201%20%28Must%20be%20Leftmost%29%3A%5CnScan%20Down%20to%20Row%205%5Cn%5BSouth%5D%22%20fillcolor%3D%22%230857C3%22%20fontcolor%3D%22white%22%5D%3B%20Col2%20%5Blabel%3D%22Col%202%20%28col_index_num%20%3D%202%29%3A%5CnSlide%20Right%5Cn%5BCassandra%20Brandow%5D%22%20fillcolor%3D%22%2371C5E8%22%20fontcolor%3D%22%23002171%22%5D%3B%20Blocked%20%5Blabel%3D%22Col%20H%20%28Manager_Code%29%3A%5CnBLOCKED%20%28Cannot%20Look%20Left%29%22%20fillcolor%3D%22%23FEE2E2%22%20fontcolor%3D%22%23991B1B%22%5D%3B%20Key%20-%3E%20Col1%20-%3E%20Col2%3B%20Col1%20-%3E%20Blocked%20%5Bstyle%3Ddashed%20color%3D%22%23991B1B%22%20label%3D%22X%22%5D%3B%20%7D)

```excel
=VLOOKUP(lookup_value, table_array, col_index_num, [range_lookup])
```

- **`lookup_value`**: What you are searching for (e.g., `'1_Dataset'!C2`, which holds `"South"`).
- **`table_array`**: The lookup range where your key **must sit in the very first column** (e.g., `'1_Dataset'!$I$1:$J$5`).
- **`col_index_num`**: Which column inside that highlighted box holds your answer (`1` = `Region`, `2` = `Regional_Manager`).
- **`[range_lookup]`**: Always pass **`FALSE`** (or `0`) for an exact match (`SQL =`). Leaving this blank defaults to `TRUE` (approximate match), which silently returns wrong rows on unsorted keys.

```excel
=VLOOKUP('1_Dataset'!C2, '1_Dataset'!$I$1:$J$5, 2, FALSE)
```

---

## 2. HLOOKUP: VLOOKUP Tipped on Its Side ↔️

`HLOOKUP` stands for **Horizontal Lookup**. Instead of scanning down a leftmost column, it scans **across the very top row** from left to right and drops **downward** by a row index number.

**Extra Example:** Picture a university lecture timetable where the days of the week (`Monday`, `Tuesday`, `Wednesday`) run across the top header row, and the course times stack downward underneath each day.

```excel
=HLOOKUP(lookup_value, table_array, row_index_num, [range_lookup])
```

```excel
=HLOOKUP('1_Dataset'!D2, '1_Dataset'!$B$14:$E$16, 2, FALSE)
```

---

## 3. MATCH: The 1-Based Position Finder 🧭

`MATCH` does **not** return text or prices—it only returns an **integer position** (`1, 2, 3...`) telling you where an item lives inside a single 1D row or column. In Python/pandas terms, it is the 1-indexed equivalent of `list.index(key) + 1`.

**Extra Example:** Imagine searching a library catalog computer for a textbook title. The screen does not hand you the physical book—it simply outputs *"Shelf #3."*

```excel
=MATCH(lookup_value, lookup_array, [match_type])
```

- **`lookup_array`**: Must be a single 1D strip (one column like `$I$2:$I$5` or one row like `$B$19:$E$19`).
- **`[match_type]`**: `0` for exact match; `1` for largest value $\le$ `lookup_value` (ascending brackets); `-1` for smallest value $\ge$ `lookup_value` (descending brackets).

```excel
=MATCH("Central", '1_Dataset'!$I$2:$I$5, 0)
```

*(In `I2:I5`, `"West"` is 1, `"East"` is 2, and `"Central"` is **3**.)*

---

## 4. INDEX + MATCH: Breaking the Left-Lookup Barrier 🧩

`INDEX` is the exact opposite of `MATCH`: you hand `INDEX` a grid and a `(row_num, column_num)` coordinate, and it returns whatever value sits at that intersection—just like `df.iloc[row - 1, col - 1]`.

When you nest `MATCH` inside `INDEX`, `MATCH` finds the row coordinate dynamically while `INDEX` pulls the answer from **any column**—including columns to the **left** of your lookup key!

```excel
=INDEX(return_column, MATCH(lookup_value, key_column, 0))
```

In our `People` table (`H1:J5`), `Manager_Code` (`H`) sits to the **left** of `Region` (`I`). `VLOOKUP` fails here, whereas `INDEX + MATCH` handles it cleanly:

```excel
=INDEX('1_Dataset'!$H$2:$H$5, MATCH('1_Dataset'!C6, '1_Dataset'!$I$2:$I$5, 0))
```

Even better, if someone inserts new columns between `H` and `I`, Excel updates both range references automatically instead of breaking a hardcoded column index.

---

## 5. XLOOKUP: The Modern All-in-One Replacement 👑

Available in Excel 365, Excel 2021+, and Google Sheets, `XLOOKUP` replaces `VLOOKUP`, `HLOOKUP`, and basic `INDEX + MATCH` with a single, clean syntax. Instead of counting columns, you point independently at your search column and your answer column.

> "Simplicity is about subtracting the obvious and adding the meaningful."
> – John Maeda

```excel
=XLOOKUP(lookup_value, lookup_array, return_array, [if_not_found], [match_mode], [search_mode])
```

Why `XLOOKUP` feels closest to `pd.merge(..., how="left").fillna()`:

1. **Exact match by default:** `match_mode` defaults to `0`—no more forgetting `, FALSE`.
2. **Built-in null handling:** The 4th argument `[if_not_found]` replaces `#N/A` cleanly without wrapping everything in `IFERROR()`.
3. **Reverse search (`search_mode = -1`):** Scans from bottom to top so you can grab the *latest* transaction for a customer or region in one step.

```excel
=XLOOKUP('1_Dataset'!A2, '1_Dataset'!$H$9:$H$11, '1_Dataset'!$I$9:$I$11, "No")
```

### Quick Side-by-Side Comparison

| Feature | VLOOKUP | HLOOKUP | INDEX + MATCH | XLOOKUP |
| --- | --- | --- | --- | --- |
| **Direction** | Vertical only | Horizontal only | Any (1D or 2D) | Any (1D or 2D) |
| **Look Left / Up?** | No | No | **Yes** | **Yes** |
| **Exact Match Default?** | No (`FALSE` required) | No (`FALSE` required) | No (`0` required) | **Yes (`0` default)** |
| **Survives Column Inserts?** | No | No | **Yes** | **Yes** |
| **Built-in Fallback?** | No | No | No | **Yes (`[if_not_found]`)** |

---

## 6. Practice Arena: 15 Exercises on the Superstore Google Sheet 🏋️‍♂️

Open the **`2_Exercises`** tab in the [Superstore Google Sheets Workbook](https://docs.google.com/spreadsheets/d/14Kmj-TcMeFAy2-LfXGiUZ3SfqfLe_7yfsXlpSd-oQOM/edit?usp=sharing), make a copy to your Drive, and type your formulas into **Column E**. Column G will automatically verify your output!

| # | Focus | Exercise Prompt (Referencing `'1_Dataset'`) | Expected Result |
| --- | --- | --- | --- |
| **1** | `VLOOKUP` (Right) | Pull `Regional_Manager` for Order row 2 (`'1_Dataset'!C2`) from `People` (`'1_Dataset'!$I$1:$J$5`). | `Cassandra Brandow` |
| **2** | `VLOOKUP` (Flag) | Check if Order row 4 (`'1_Dataset'!A4`) appears in `Returns` (`'1_Dataset'!$H$8:$I$11`). | `Yes` |
| **3** | `HLOOKUP` (Exact) | Get `Est_Days` for Order row 3 Category (`'1_Dataset'!D3`) from `Shipping_Table` (`'1_Dataset'!$B$14:$E$16`). | `2` |
| **4** | `HLOOKUP` (Exact) | Get `Handling_Fee` for Order row 5 Category (`'1_Dataset'!D5`) from `Shipping_Table` (`'1_Dataset'!$B$14:$E$16`). | `15` |
| **5** | `MATCH` (1D Index) | Find the relative row position of `"Central"` inside `'1_Dataset'!$I$2:$I$5`. | `3` |
| **6** | `INDEX` (2D Grid) | Use pure `INDEX` on `'1_Dataset'!$H$2:$J$5` (no `MATCH`) to pull `"Chuck Magee"`. | `Chuck Magee` |
| **7** | `INDEX + MATCH` (Left) | Look **left**: Get `Manager_Code` (`'1_Dataset'!$H$2:$H$5`) for Order row 6 Region (`'1_Dataset'!C6`). | `MGR-03` |
| **8** | `INDEX + 2 MATCHes` | 2D Exact: Get Discount % from `'1_Dataset'!$B$20:$E$23` for Order row 4 (`Region` `C4`, `Qty` `F4`). | `12%` |
| **9** | `XLOOKUP` (Left) | Rewrite #7 using `XLOOKUP`: Get `Manager_Code` for Order row 6 Region (`'1_Dataset'!C6`). | `MGR-03` |
| **10** | `XLOOKUP` (Fallback) | Check `Returns` (`'1_Dataset'!$H$9:$I$11`) for Order row 2 (`'1_Dataset'!A2`); return `"No"` if missing. | `No` |
| **11** | `XLOOKUP` (Reverse) | Search bottom-to-top (`search_mode = -1`) to find the **last** `"West"` `Order_ID` in `'1_Dataset'!$A$2:$C$11`. | `CA-2024-167164` |
| **12** | `XLOOKUP` (Wildcard) | Use `match_mode = 2` to find `Customer_Name` whose `Order_ID` ends with `"161389"`. | `Irene Maddox` |
| **13** | 2D Approx `MATCH` | Get Discount % for Order row 5 (`Region` `C5` = `"West"`, `Qty` `F5` = `6`) using bracket match (`1`) on Qty headers. | `10%` |
| **14** | `XLOOKUP` (Bracket) | Find South's discount (`'1_Dataset'!$B$22:$E$22`) for `Qty = 8` using `match_mode = -1` (next smaller). | `12%` |
| **15** | Composite Key Join | Join Order row 2 on **both** `Region` (`C2`) & `Category` (`D2`) against `Commission_Rules` (`'1_Dataset'!$G$20:$I$24`). | `8%` |

### Complete Formula Solutions (`3_Answer_Key`)

1. `=VLOOKUP('1_Dataset'!C2, '1_Dataset'!$I$1:$J$5, 2, FALSE)`
2. `=VLOOKUP('1_Dataset'!A4, '1_Dataset'!$H$8:$I$11, 2, FALSE)`
3. `=HLOOKUP('1_Dataset'!D3, '1_Dataset'!$B$14:$E$16, 3, FALSE)`
4. `=HLOOKUP('1_Dataset'!D5, '1_Dataset'!$B$14:$E$16, 2, FALSE)`
5. `=MATCH("Central", '1_Dataset'!$I$2:$I$5, 0)`
6. `=INDEX('1_Dataset'!$H$2:$J$5, 2, 3)`
7. `=INDEX('1_Dataset'!$H$2:$H$5, MATCH('1_Dataset'!C6, '1_Dataset'!$I$2:$I$5, 0))`
8. `=INDEX('1_Dataset'!$B$20:$E$23, MATCH('1_Dataset'!C4, '1_Dataset'!$A$20:$A$23, 0), MATCH('1_Dataset'!F4, '1_Dataset'!$B$19:$E$19, 0))`
9. `=XLOOKUP('1_Dataset'!C6, '1_Dataset'!$I$2:$I$5, '1_Dataset'!$H$2:$H$5)`
10. `=XLOOKUP('1_Dataset'!A2, '1_Dataset'!$H$9:$H$11, '1_Dataset'!$I$9:$I$11, "No")`
11. `=XLOOKUP("West", '1_Dataset'!$C$2:$C$11, '1_Dataset'!$A$2:$A$11, "None", 0, -1)`
12. `=XLOOKUP("*161389", '1_Dataset'!$A$2:$A$11, '1_Dataset'!$B$2:$B$11, "Not Found", 2)`
13. `=INDEX('1_Dataset'!$B$20:$E$23, MATCH('1_Dataset'!C5, '1_Dataset'!$A$20:$A$23, 0), MATCH('1_Dataset'!F5, '1_Dataset'!$B$19:$E$19, 1))`
14. `=XLOOKUP(8, '1_Dataset'!$B$19:$E$19, '1_Dataset'!$B$22:$E$22, 0, -1)`
15. `=ARRAYFORMULA(XLOOKUP('1_Dataset'!C2&"|"&'1_Dataset'!D2, '1_Dataset'!$G$20:$G$24&"|"&'1_Dataset'!$H$20:$H$24, '1_Dataset'!$I$20:$I$24, 0))`

---

## Conclusion: Make a Copy and Solve All 15 Rows Today

Reading syntax rules once never sticks—especially when you already have SQL and pandas at your fingertips. Open the [Superstore Google Sheets Exercise](https://docs.google.com/spreadsheets/d/14Kmj-TcMeFAy2-LfXGiUZ3SfqfLe_7yfsXlpSd-oQOM/edit?usp=sharing), click **File → Make a copy**, and clear all 15 rows on the `2_Exercises` tab without peeking at `3_Answer_Key`. Once you master `XLOOKUP` and `INDEX + MATCH` on real data, you will never get tripped up by an Excel join again.

That's all for today, folks! Thanks for reading. I'll catch you in the next post.

> "Tell me and I forget, teach me and I may remember, involve me and I learn."
> – Benjamin Franklin
