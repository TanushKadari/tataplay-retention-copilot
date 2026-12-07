-- Q1 revenue by plan
SELECT p.plan_name, ROUND(SUM(r.amount_inr),2) revenue_inr, ROUND(AVG(r.amount_inr),2) avg_recharge_inr, COUNT(DISTINCT s.subscriber_id) subscribers
FROM recharges r JOIN subscribers s USING(subscriber_id) JOIN plans p USING(plan_id)
WHERE r.status='success' GROUP BY p.plan_name ORDER BY revenue_inr DESC;
-- Q2 subscribers with no successful recharge
SELECT s.subscriber_id,s.tenure_months FROM subscribers s LEFT JOIN recharges r ON s.subscriber_id=r.subscriber_id AND r.status='success' WHERE r.recharge_id IS NULL;
-- Q3 ranking within city
WITH totals AS (SELECT s.city,s.subscriber_id,COALESCE(SUM(r.amount_inr),0) total FROM subscribers s LEFT JOIN recharges r ON s.subscriber_id=r.subscriber_id AND r.status='success' GROUP BY s.city,s.subscriber_id)
SELECT city,subscriber_id,total,RANK() OVER(PARTITION BY city ORDER BY total DESC) rnk,DENSE_RANK() OVER(PARTITION BY city ORDER BY total DESC) dense_rnk,ROW_NUMBER() OVER(PARTITION BY city ORDER BY total DESC,subscriber_id) row_num FROM totals ORDER BY city,rnk,row_num;
-- Q4 running total for TP00010
SELECT recharge_id,recharge_date,amount_inr,SUM(amount_inr) OVER(ORDER BY recharge_date,recharge_id ROWS UNBOUNDED PRECEDING) running_total FROM recharges WHERE subscriber_id='TP00010' AND status='success';
