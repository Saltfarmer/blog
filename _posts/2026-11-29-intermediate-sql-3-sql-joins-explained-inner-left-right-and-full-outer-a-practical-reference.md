---
title: "Intermediate SQL 3 : SQL Joins Explained — INNER, LEFT, RIGHT, and FULL OUTER: A Practical Reference"
lang: en
series: "Intermediate SQL"
series_order: 3
excerpt: "Time to connect the dots across multiple tables! In this post, we break down how relational joins work under the hood and walk through INNER, LEFT, RIGHT, and FULL OUTER joins using real college football and Crunchbase startup datasets."
takeaways:
  - "Relational tables connect through shared join keys using JOIN and ON, and short table aliases keep multi-table queries clean and readable."
  - "INNER JOIN keeps only matching rows from both tables, whereas LEFT JOIN preserves every row from the left (FROM) table and fills unmatched right-side columns with NULL."
  - "Prefer LEFT JOIN over RIGHT JOIN by swapping table order for readability, and use FULL OUTER JOIN with CASE and COUNT to audit overlap and missing records across two datasets."
header:
  teaser: /assets/images/intermediate-sql-banner.jpg
comments: true
share: true
categories:
  - Data Engineering
tags:
  - sql
  - intermediate sql
  - sql joins
  - relational database
  - data analysis
  - database
---

Hello everyone! Welcome back to the **Intermediate SQL** series.

In the previous post, we learned how to collapse thousands of single-table rows into clean vertical summaries using `COUNT`, `SUM`, `MIN`, `MAX`, `AVG`, and `DISTINCT`. Up to this point, though, every query we have written has pulled data from just **one table at a time**.

In real-world analytics and data engineering, data rarely lives in one giant flat spreadsheet. Instead, relational databases split information across multiple tables that "relate" to one another through shared identifier columns. Think about how a platform like X (formerly Twitter) stores data: rather than repeating a user's bio, follower count, and signup date on every single tweet row they ever post, it stores tweets in one table and user profiles in another. Whenever you need to analyze tweet activity by user segment, you connect those two tables together on the fly.

In this post, we are going to cover the mechanics of **`JOIN` and `ON**`, \*\*table aliases**, and all four core join types—**`INNER JOIN`**, **`LEFT JOIN`**, **`RIGHT JOIN`**, and **`FULL OUTER JOIN`**—using two classic datasets: college football rosters and Crunchbase startup acquisitions.

## Quick Cheat Sheet: How SQL Join Types Compare

![]({{site.baseurl}}/assets/images/pasted-1795931838375.png)

Before diving into code, here is a high-level map of how each join decides which rows survive into your final result set:

| Join Type | Alternative Syntax | What Rows It Keeps | How It Treats Unmatched Rows | Common Use Case |
| --- | --- | --- | --- | --- |
| `INNER JOIN` | `JOIN` | Only rows that match in **both** tables | Drops unmatched rows from both sides | Analyzing complete records where both entities must exist |
| `LEFT JOIN` | `LEFT OUTER JOIN` | **All** rows from the left (`FROM`) table + matches from the right | Fills missing right-table columns with `NULL` | Preserving a primary entity list while enriching optional attributes |
| `RIGHT JOIN` | `RIGHT OUTER JOIN` | **All** rows from the right (`JOIN`) table + matches from the left | Fills missing left-table columns with `NULL` | Rarely used; usually rewritten as a `LEFT JOIN` |
| `FULL OUTER JOIN` | `FULL JOIN` | **All** rows from **both** tables, matched or not | Fills missing columns on either side with `NULL` | Data reconciliation and auditing overlap between two sources |

## The Anatomy of a Join: `JOIN`, `ON`, and Aliases

To see how joins work in practice, let's look at two tables from a college football dataset:

- `benn.college_football_players`: Contains player-level details such as player name, position, `weight`, and `school_name` (10 columns).
- `benn.college_football_teams`: Contains school-level details such as `school_name`, division, and `conference` (5 columns).

Suppose we want to find out which athletic conference has the heaviest players on average. `weight` lives in the players table, while `conference` lives in the teams table. Here is how we bridge them:

```sql
SELECT
  teams.conference AS conference,
  AVG(players.weight) AS average_weight
FROM benn.college_football_players players
JOIN benn.college_football_teams teams
  ON teams.school_name = players.school_name
GROUP BY teams.conference
ORDER BY AVG(players.weight) DESC;
```

Let's break down the three moving parts making this work:

### 1. Mapping Keys with `JOIN` and `ON`

Even though `ON` appears after `JOIN`, it helps to read it first because it defines the relationship rule. In both tables, the shared column is `school_name` (often called a **join key** or **foreign key** mapping).

When SQL executes `ON teams.school_name = players.school_name`, it inspects each row in `players`—for example, Wake Forest wide receiver Michael Campanaro—and searches `teams` for `school_name = 'Wake Forest'`. When it finds a match, it glues the 5 columns from `teams` onto the 10 columns from `players`, producing a wider 15-column combined row.

### 2. Shortening Table Names with Aliases

Typing `benn.college_football_players.school_name` repeatedly gets tedious fast. You can assign a short **table alias** right after the table name in the `FROM` and `JOIN` clauses (with or without the optional `AS` keyword):

```sql
FROM benn.college_football_players players
JOIN benn.college_football_teams teams
```

Just like column aliases, stick to lowercase `snake_case` for table aliases. Once declared, you reference columns cleanly as `players.weight` or `teams.conference`.

### 3. Selecting Columns (`*` vs. `table.*`) and Name Collisions

If you run `SELECT *` on a joined query, SQL returns **every column from both tables**:

```sql
SELECT *
FROM benn.college_football_players players
JOIN benn.college_football_teams teams
  ON teams.school_name = players.school_name;
```

If you only want all columns from one of the tables, scope the wildcard to its alias using `SELECT players.*`.

Watch out for **identical column names** across tables. Both `players` and `teams` have a column named `school_name`. In many SQL editors and BI tools, returning two columns with the exact same output name causes one column to overwrite or shadow the other. Whenever two joined tables share a column name, alias them explicitly:

```sql
SELECT
  players.school_name AS players_school_name,
  teams.school_name AS teams_school_name
FROM benn.college_football_players players
JOIN benn.college_football_teams teams
  ON teams.school_name = players.school_name;
```

## `INNER JOIN`: Keeping Only the Intersection

When you write `JOIN` by itself, SQL defaults to an **`INNER JOIN`**. You can write either `JOIN` or `INNER JOIN`—they behave identically.

In set-theory terms, an `INNER JOIN` returns the **intersection** of two tables:

- If a player attends a college that does not exist in `benn.college_football_teams`, that player is dropped from the results.
- If a school sits in `benn.college_football_teams` with zero matching players in `players`, that school is dropped too.

> **Pro Tip — Watch Out for Duplicate Join Keys:** An `INNER JOIN` does not deduplicate rows. If `'Wake Forest'` appeared three separate times in `benn.college_football_teams`, SQL would match Michael Campanaro to all three rows, triplicating him in your output! Always check the uniqueness (cardinality) of your join keys before aggregating joined tables, or your `SUM` and `COUNT` metrics will silently inflate.

## Outer Joins: Introducing the Crunchbase Dataset

In real data warehouses, tables rarely match 100% cleanly. When you want to keep unmatched rows from one or both tables instead of silently dropping them, you reach for **Outer Joins**: `LEFT JOIN`, `RIGHT JOIN`, and `FULL OUTER JOIN`.

To see how outer joins handle missing matches, let's switch to a two-table Crunchbase startup dataset (where rows were intentionally removed from both tables to simulate real-world gaps):

- `tutorial.crunchbase_companies`: One row per startup, uniquely identified by `permalink` (e.g., `/company/club-domains`), alongside company name, `state_code`, and funding columns.
- `tutorial.crunchbase_acquisitions`: One row per acquisition event. It contains `company_permalink` (the startup that got acquired) and `acquirer_permalink` (the company that bought it)—both of which map back to `permalink` in `crunchbase_companies`.

> **Note:** Having two foreign keys in one table pointing to the same lookup table is super common in business data. For instance, an `emails` table might store both `sender_email` and `recipient_email`, each mapping to the same `users` table depending on which side of the transaction you are analyzing.

## `LEFT JOIN`: Preserving Your Primary Table

Let's first run an `INNER JOIN` between `crunchbase_companies` and `crunchbase_acquisitions` on the acquired company's permalink:

```sql
SELECT
  companies.permalink AS companies_permalink,
  companies.name AS companies_name,
  acquisitions.company_permalink AS acquisitions_permalink,
  acquisitions.acquired_at AS acquired_date
FROM tutorial.crunchbase_companies companies
JOIN tutorial.crunchbase_acquisitions acquisitions
  ON companies.permalink = acquisitions.company_permalink;
```

Two things stand out here:

1. Only companies that appear in **both** tables (like `#waywire` and `1000memories`) show up. Unacquired companies disappear completely.
2. `"280 North"` appears **twice** because it has two separate rows in `crunchbase_acquisitions`—one-to-many matches still expand rows in any join.

Now change `JOIN` to **`LEFT JOIN`** (also valid as `LEFT OUTER JOIN`):

```sql
SELECT
  companies.permalink AS companies_permalink,
  companies.name AS companies_name,
  acquisitions.company_permalink AS acquisitions_permalink,
  acquisitions.acquired_at AS acquired_date
FROM tutorial.crunchbase_companies companies
LEFT JOIN tutorial.crunchbase_acquisitions acquisitions
  ON companies.permalink = acquisitions.company_permalink;
```

`LEFT JOIN` tells the database: **"Keep every single row from the left table (`FROM tutorial.crunchbase_companies`), whether or not it has a match in `crunchbase_acquisitions`."**

For startups that were never acquired, SQL still includes the company row and fills `acquisitions_permalink` and `acquired_date` with `NULL`.

### Combining `LEFT JOIN` with Aggregations

Because `LEFT JOIN` preserves unmatched rows as `NULL` on the right side, pairing it with `COUNT(DISTINCT ...)` (from our previous post!) makes conversion-rate and coverage analysis effortless. Here is how to count total startups versus acquired startups per US state:

```sql
SELECT
  companies.state_code,
  COUNT(DISTINCT companies.permalink) AS unique_companies,
  COUNT(DISTINCT acquisitions.company_permalink) AS acquired_companies
FROM tutorial.crunchbase_companies companies
LEFT JOIN tutorial.crunchbase_acquisitions acquisitions
  ON companies.permalink = acquisitions.company_permalink
WHERE companies.state_code IS NOT NULL
GROUP BY companies.state_code
ORDER BY acquired_companies DESC;
```

Notice why this works so cleanly: `COUNT(DISTINCT companies.permalink)` counts every startup in that state, while `COUNT(DISTINCT acquisitions.company_permalink)` automatically ignores the `NULL`s on unacquired companies!

## `RIGHT JOIN`: Why Analysts Usually Flip It to `LEFT JOIN`

A **`RIGHT JOIN`** (or `RIGHT OUTER JOIN`) is simply the mirror image of a `LEFT JOIN`: it keeps **all** rows from the right table (the one named after `RIGHT JOIN`) and only matching rows from the left table (`FROM`).

For example, this `RIGHT JOIN` produces the **exact same result** as our `LEFT JOIN` query above:

```sql
SELECT
  companies.permalink AS companies_permalink,
  companies.name AS companies_name,
  acquisitions.company_permalink AS acquisitions_permalink,
  acquisitions.acquired_at AS acquired_date
FROM tutorial.crunchbase_acquisitions acquisitions
RIGHT JOIN tutorial.crunchbase_companies companies
  ON companies.permalink = acquisitions.company_permalink;
```

In practice, you will rarely see `RIGHT JOIN` in production analytics code. Anything a `RIGHT JOIN` can do can be written as a `LEFT JOIN` simply by putting your primary anchor table in the `FROM` clause first. Sticking to `LEFT JOIN` keeps queries reading consistently from top to bottom—especially when you start chaining four or five joins together in a single pipeline.

## `FULL OUTER JOIN`: Auditing Overlap and Unmatched Records

While `LEFT JOIN` and `RIGHT JOIN` preserve unmatched rows from *one* side, **`FULL OUTER JOIN`** (or simply `FULL JOIN`) preserves unmatched rows from **both** tables simultaneously. If a company has no acquisition record, its acquisition columns become `NULL`; if an acquisition record points to a company missing from `crunchbase_companies`, its company columns become `NULL`.

You won't use `FULL OUTER JOIN` for everyday reporting, because rows with `NULL`s on both sides can get messy fast. Where it truly shines is **data quality auditing and reconciliation**—measuring exactly how much two tables overlap and how many orphaned records sit on each side:

```sql
SELECT
  COUNT(CASE WHEN companies.permalink IS NOT NULL AND acquisitions.company_permalink IS NULL
             THEN companies.permalink ELSE NULL END) AS companies_only,
  COUNT(CASE WHEN companies.permalink IS NOT NULL AND acquisitions.company_permalink IS NOT NULL
             THEN companies.permalink ELSE NULL END) AS both_tables,
  COUNT(CASE WHEN companies.permalink IS NULL AND acquisitions.company_permalink IS NOT NULL
             THEN acquisitions.company_permalink ELSE NULL END) AS acquisitions_only
FROM tutorial.crunchbase_companies companies
FULL JOIN tutorial.crunchbase_acquisitions acquisitions
  ON companies.permalink = acquisitions.company_permalink;
```

> **Pro Tip — Don't Count the Wrong Column in `FULL JOIN`:** Look closely at the third `COUNT(CASE WHEN ...)` expression (`acquisitions_only`). Inside `THEN`, you **must** reference `acquisitions.company_permalink`, not `companies.permalink`. For rows that only exist in `acquisitions`, `companies.permalink` is `NULL`—and since `COUNT()` ignores `NULL`s, counting `companies.permalink` would falsely return `0`!

## In Summary

We just unlocked multi-table querying in SQL! Whenever you need to combine two tables, walk through this quick decision checklist:

1. **Pick your anchor table first** and put it in the `FROM` clause with a clean lowercase alias.
2. **Use `INNER JOIN` (`JOIN`)** when you strictly want records that exist in both tables.
3. \*\*Use `LEFT JOIN**` as your default outer join whenever you want to keep every row from your primary table and safely inspect `NULL`s where related records don't exist yet.
4. \*\*Use `FULL OUTER JOIN` + `COUNT(CASE WHEN ...)**` when reconciling two datasets to quantify matched vs. orphaned records on both sides.

Now that you know how to join tables together, a subtle trap awaits: **where you place your filter conditions (`WHERE` vs. `ON`) dramatically changes what a `LEFT JOIN` returns!** In the next post, we will unpack `WHERE` vs. `ON` in SQL joins—plus how to stack tables vertically with `UNION` and `UNION ALL`. See you in the next post!

> "The goal is to turn data into information, and information into insight."
> – Carly Fiorina
