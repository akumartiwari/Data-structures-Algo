# SQL Notes

These notes use standard SQL. Small syntax differences exist between MySQL,
PostgreSQL, SQL Server, and Oracle.

## 1. Relational database basics

- A **database** contains tables.
- A **table** contains rows (records) and columns (attributes).
- A **primary key** uniquely identifies each row.
- A **foreign key** links a row to a row in another table.
- SQL is generally grouped into:
  - **DDL**: `CREATE`, `ALTER`, `DROP`
  - **DML**: `INSERT`, `UPDATE`, `DELETE`
  - **DQL**: `SELECT`
  - **TCL**: `COMMIT`, `ROLLBACK`
  - **DCL**: `GRANT`, `REVOKE`

Example schema:

```sql
CREATE TABLE departments (
    department_id INT PRIMARY KEY,
    name          VARCHAR(100) NOT NULL UNIQUE
);

CREATE TABLE employees (
    employee_id   INT PRIMARY KEY,
    name          VARCHAR(100) NOT NULL,
    department_id INT,
    salary        DECIMAL(10, 2) CHECK (salary >= 0),
    manager_id    INT,
    hired_at      DATE NOT NULL,
    FOREIGN KEY (department_id) REFERENCES departments(department_id),
    FOREIGN KEY (manager_id) REFERENCES employees(employee_id)
);
```

## 2. Inserting, reading, updating, and deleting data

```sql
INSERT INTO departments (department_id, name)
VALUES (1, 'Engineering'), (2, 'Sales');

INSERT INTO employees
    (employee_id, name, department_id, salary, manager_id, hired_at)
VALUES
    (101, 'Asha', 1, 90000, NULL, '2024-01-15'),
    (102, 'Ravi', 1, 70000, 101,  '2024-06-01'),
    (103, 'Mina', 2, 65000, NULL, '2023-08-20');

SELECT employee_id, name, salary
FROM employees
WHERE salary >= 70000
ORDER BY salary DESC, name ASC;

UPDATE employees
SET salary = salary * 1.10
WHERE employee_id = 102;

DELETE FROM employees
WHERE employee_id = 103;
```

Always use a `WHERE` clause for targeted `UPDATE` and `DELETE` statements.

## 3. Filtering and NULL

```sql
SELECT *
FROM employees
WHERE department_id IN (1, 2)
  AND salary BETWEEN 70000 AND 100000
  AND name LIKE 'A%';
```

`NULL` means unknown or missing; it is not equal to zero or an empty string.
Use `IS NULL` and `IS NOT NULL`, not `= NULL`.

```sql
SELECT name
FROM employees
WHERE manager_id IS NULL;

SELECT name, COALESCE(manager_id, 0) AS manager_id
FROM employees;
```

## 4. Aggregation

`COUNT`, `SUM`, `AVG`, `MIN`, and `MAX` calculate values over rows.
`GROUP BY` creates groups, while `HAVING` filters groups after aggregation.

```sql
SELECT department_id,
       COUNT(*) AS employee_count,
       ROUND(AVG(salary), 2) AS average_salary,
       MAX(salary) AS highest_salary
FROM employees
GROUP BY department_id
HAVING AVG(salary) >= 70000;
```

`WHERE` filters rows before grouping; `HAVING` filters groups after grouping.

## 5. Joins

```sql
-- Only employees with a matching department.
SELECT e.name, d.name AS department
FROM employees AS e
INNER JOIN departments AS d
    ON d.department_id = e.department_id;

-- All departments, including departments with no employees.
SELECT d.name AS department, COUNT(e.employee_id) AS employee_count
FROM departments AS d
LEFT JOIN employees AS e
    ON e.department_id = d.department_id
GROUP BY d.department_id, d.name;

-- Self-join: show each employee's manager.
SELECT e.name AS employee, m.name AS manager
FROM employees AS e
LEFT JOIN employees AS m
    ON m.employee_id = e.manager_id;
```

Common join types:

- `INNER JOIN`: rows present in both tables.
- `LEFT JOIN`: every row from the left table and matching right rows.
- `RIGHT JOIN`: every row from the right table (less commonly used).
- `FULL OUTER JOIN`: every row from both tables (not supported by every database).
- `CROSS JOIN`: every possible pair of rows.

## 6. Subqueries and CTEs

Find employees earning above the company average:

```sql
SELECT name, salary
FROM employees
WHERE salary > (SELECT AVG(salary) FROM employees);
```

`EXISTS` checks whether a related row exists:

```sql
SELECT d.name
FROM departments AS d
WHERE EXISTS (
    SELECT 1
    FROM employees AS e
    WHERE e.department_id = d.department_id
);
```

A Common Table Expression (CTE) names a temporary result for one statement:

```sql
WITH department_stats AS (
    SELECT department_id, AVG(salary) AS average_salary
    FROM employees
    GROUP BY department_id
)
SELECT d.name, ROUND(s.average_salary, 2) AS average_salary
FROM department_stats AS s
JOIN departments AS d ON d.department_id = s.department_id;
```

## 7. Window functions

Window functions calculate across related rows without collapsing them.

```sql
SELECT name,
       department_id,
       salary,
       RANK() OVER (
           PARTITION BY department_id
           ORDER BY salary DESC
       ) AS department_rank,
       AVG(salary) OVER (
           PARTITION BY department_id
       ) AS department_average
FROM employees;
```

Useful functions include `ROW_NUMBER`, `RANK`, `DENSE_RANK`, `LAG`, `LEAD`,
`SUM`, and `AVG` with `OVER (...)`.

## 8. `CASE` expressions

```sql
SELECT name,
       salary,
       CASE
           WHEN salary >= 90000 THEN 'Senior'
           WHEN salary >= 70000 THEN 'Mid-level'
           ELSE 'Junior'
       END AS salary_band
FROM employees;
```

## 9. Constraints and indexes

Useful constraints are `PRIMARY KEY`, `FOREIGN KEY`, `NOT NULL`, `UNIQUE`,
`CHECK`, and `DEFAULT`.

Indexes speed up reads but add storage cost and can slow inserts and updates.
Index columns commonly used in filtering, joining, or ordering:

```sql
CREATE INDEX idx_employees_department
    ON employees (department_id);

CREATE INDEX idx_employees_department_salary
    ON employees (department_id, salary);
```

Use the database's query-plan tool, such as `EXPLAIN`, to verify whether an
index is useful:

```sql
EXPLAIN
SELECT *
FROM employees
WHERE department_id = 1
  AND salary >= 70000;
```

## 10. Transactions and ACID

A transaction groups operations into one all-or-nothing unit.

```sql
START TRANSACTION;

UPDATE employees
SET salary = salary - 1000
WHERE employee_id = 101;

UPDATE employees
SET salary = salary + 1000
WHERE employee_id = 102;

COMMIT;
-- Use ROLLBACK instead of COMMIT if a validation step fails.
```

ACID means:

- **Atomicity**: all operations succeed or none do.
- **Consistency**: constraints remain valid.
- **Isolation**: concurrent transactions do not corrupt each other.
- **Durability**: committed changes survive failures.

## 11. Views and normalization

A view stores a query definition and can simplify repeated reads:

```sql
CREATE VIEW employee_directory AS
SELECT e.name AS employee, d.name AS department, e.hired_at
FROM employees AS e
JOIN departments AS d ON d.department_id = e.department_id;

SELECT *
FROM employee_directory
WHERE department = 'Engineering';
```

Normalization reduces duplication and update anomalies:

- **1NF**: each column stores atomic values; no repeating groups.
- **2NF**: 1NF plus every non-key column depends on the whole key.
- **3NF**: 2NF plus non-key columns do not depend on other non-key columns.

In practice, keep departments in `departments` rather than repeating the
department name in every employee row.

## 12. Query execution order

Although a query is written starting with `SELECT`, it is logically processed
approximately in this order:

```text
FROM / JOIN
WHERE
GROUP BY
HAVING
SELECT
DISTINCT
ORDER BY
LIMIT / OFFSET
```

This explains why a `SELECT` alias usually cannot be used in the same query's
`WHERE` clause.

## 13. Practical rules

1. Select explicit columns instead of relying on `SELECT *` in application code.
2. Use parameters or prepared statements for user input; never concatenate input
   into SQL.
3. Use meaningful primary and foreign keys.
4. Check `NULL` behavior when using aggregates and joins.
5. Add indexes based on measured query patterns, not speculation.
6. Test destructive statements with a `SELECT` using the same `WHERE` clause.
7. Keep transactions short and commit or roll back explicitly.
