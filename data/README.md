# Dataset Notes

- **File:** `../Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv`
- **Source:** Kevin Hillstrom's MineThatData E-Mail Analytics And Data Mining Challenge (2008), 64,000 customers, 12 columns.
- **Treatment (`segment`):** Randomly assigned into `Mens E-Mail` (21,307), `Womens E-Mail` (21,387), and `No E-Mail` (21,306).
- **Features used (7):** `recency` (months since last purchase, 1-12), `history` (past 12-month spend in $), `mens` (0/1), `womens` (0/1), `zip_code` (`Rural`/`Surburban`/`Urban`), `newbie` (0/1), `channel` (`Phone`/`Web`/`Multichannel`).
- **Excluded columns:** `history_segment` (coarse bracketed version of `history`), `segment` (treatment assignment), `visit` (target), `conversion` and `spend` (post-treatment outcomes).
- **Duplicate rows:** 6,562 exact duplicate rows (10.25%) exist across all 12 columns. They are retained because there is no customer ID, and customers with discrete/binary features and zero spend/visit legitimately collide.
