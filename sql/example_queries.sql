-- Example analyst queries against data/ipl.duckdb
-- Run:  duckdb data/ipl.duckdb < sql/example_queries.sql   (or via the duckdb Python API)

-- 1. Death-over economy leaders, 2024-26 (min 20 overs at the death)
SELECT bowler,
       SUM(CASE WHEN is_legal THEN 1 ELSE 0 END) / 6.0             AS overs,
       SUM(bowler_runs) * 6.0 / SUM(CASE WHEN is_legal THEN 1 END) AS economy,
       SUM(CASE WHEN bowler_wicket THEN 1 ELSE 0 END)              AS wickets
FROM fact_deliveries
WHERE phase = 'Death' AND season BETWEEN 2024 AND 2026
GROUP BY bowler
HAVING overs >= 20
ORDER BY economy
LIMIT 15;

-- 2. Head-to-head record between two franchises
SELECT final_winner, COUNT(*) AS wins
FROM dim_match
WHERE (team1, team2) IN (('Chennai Super Kings','Mumbai Indians'), ('Mumbai Indians','Chennai Super Kings'))
  AND final_winner IS NOT NULL
GROUP BY 1;

-- 3. Batter vs bowler match-up (balls, runs, dismissals)
SELECT batter, bowler,
       SUM(CASE WHEN faced THEN 1 ELSE 0 END) AS balls,
       SUM(batter_runs)                       AS runs,
       SUM(CASE WHEN bowler_wicket AND player_out = batter THEN 1 ELSE 0 END) AS dismissals
FROM fact_deliveries
WHERE batter = 'V Kohli'
GROUP BY ALL
HAVING balls >= 30
ORDER BY dismissals DESC, runs * 1.0 / balls
LIMIT 10;

-- 4. Each franchise's phase DNA this season
SELECT team, phase, ROUND(run_rate, 2) AS run_rate, ROUND(boundary_pct * 100, 1) AS boundary_pct
FROM v_team_phase_season
WHERE season = 2026
ORDER BY team, phase;

-- 5. Venue par scores
SELECT * FROM v_venue_profile WHERE matches >= 20 ORDER BY par_score DESC;
