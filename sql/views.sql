-- Analytical views on top of the IPL star schema (DuckDB SQL)

-- Batting card per player per match
CREATE OR REPLACE VIEW v_batting_innings AS
SELECT match_id, season, batting_team, batter,
       SUM(batter_runs)                         AS runs,
       SUM(CASE WHEN faced THEN 1 ELSE 0 END)   AS balls,
       SUM(CASE WHEN is_four THEN 1 ELSE 0 END) AS fours,
       SUM(CASE WHEN is_six  THEN 1 ELSE 0 END) AS sixes
FROM fact_deliveries
GROUP BY ALL;

-- Dismissals (a batter can be out off a delivery where he is the non-striker)
CREATE OR REPLACE VIEW v_dismissals AS
SELECT match_id, season, player_out AS batter, dismissal_kind, bowler
FROM fact_deliveries
WHERE team_wicket;

-- Bowling figures per player per match
CREATE OR REPLACE VIEW v_bowling_innings AS
SELECT match_id, season, bowling_team, bowler,
       SUM(CASE WHEN is_legal THEN 1 ELSE 0 END)       AS legal_balls,
       SUM(bowler_runs)                                AS runs_conceded,
       SUM(CASE WHEN bowler_wicket THEN 1 ELSE 0 END)  AS wickets,
       SUM(CASE WHEN is_dot THEN 1 ELSE 0 END)         AS dots
FROM fact_deliveries
GROUP BY ALL;

-- Team phase profile per season: the "playing DNA" of each franchise
CREATE OR REPLACE VIEW v_team_phase_season AS
SELECT season, batting_team AS team, phase,
       SUM(total_runs) * 6.0 / NULLIF(SUM(CASE WHEN is_legal THEN 1 END), 0) AS run_rate,
       SUM(CASE WHEN team_wicket THEN 1 ELSE 0 END) * 1.0
           / COUNT(DISTINCT match_id)                                    AS wkts_per_match,
       AVG(CASE WHEN is_legal THEN CAST(is_boundary AS INT) END)         AS boundary_pct,
       AVG(CASE WHEN is_legal THEN CAST(is_dot AS INT) END)              AS dot_pct
FROM fact_deliveries
GROUP BY ALL;

-- Venue profile: par score and chase success
CREATE OR REPLACE VIEW v_venue_profile AS
WITH f AS (
  SELECT i.*, m.toss_decision, m.toss_winner
  FROM agg_innings i JOIN dim_match m USING (match_id)
  WHERE NOT i.reduced_or_dls AND i.result_type <> 'no result'
)
SELECT venue,
       COUNT(DISTINCT match_id)                                        AS matches,
       AVG(CASE WHEN innings = 1 THEN runs END)                        AS avg_first_inn,
       MEDIAN(CASE WHEN innings = 1 THEN runs END)                     AS par_score,
       AVG(CASE WHEN innings = 2 THEN CAST(won AS INT) END)            AS chase_win_pct
FROM f
GROUP BY venue;
