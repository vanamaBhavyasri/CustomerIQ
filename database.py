import sqlite3
import pandas as pd

# 1. Database file name
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

DB_NAME = Path(
    os.environ.get("DATABASE_PATH", BASE_DIR / "customeriq.db")
)

# 2. Connect to the database
def get_connection():
    conn = sqlite3.connect(DB_NAME)
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


# 3. Create customer table
def init_db():
    conn = get_connection()

    conn.execute("""
        CREATE TABLE IF NOT EXISTS customers (
            customer_id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            age INTEGER NOT NULL CHECK(age BETWEEN 1 AND 120),
            gender TEXT NOT NULL,
            annual_income REAL NOT NULL CHECK(annual_income > 0),
            spending_score INTEGER NOT NULL
                CHECK(spending_score BETWEEN 1 AND 100),
            cluster INTEGER DEFAULT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    conn.commit()
    conn.close()



# 4. Add a new customer with predicted segment
def add_customer(name, age, gender, annual_income, spending_score, cluster):

    conn = get_connection()

    cursor = conn.execute("""
        INSERT INTO customers
        (name, age, gender, annual_income, spending_score, cluster)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (
        name,
        age,
        gender,
        annual_income,
        spending_score,
        int(cluster)
    ))

    customer_id = cursor.lastrowid

    conn.commit()
    conn.close()

    return customer_id


# 5. Get all customers
def get_customers():

    conn = get_connection()

    df = pd.read_sql_query(
        "SELECT * FROM customers ORDER BY customer_id",
        conn
    )

    conn.close()

    return df



# 6. Update customer details
def update_customer(
    customer_id,
    name,
    age,
    gender,
    annual_income,
    spending_score,
    cluster
):

    conn = get_connection()

    cursor = conn.execute("""
        UPDATE customers
        SET name = ?,
            age = ?,
            gender = ?,
            annual_income = ?,
            spending_score = ?,
            cluster = ?
        WHERE customer_id = ?
    """, (
        name,
        age,
        gender,
        annual_income,
        spending_score,
        cluster,
        customer_id
    ))

    conn.commit()
    updated = cursor.rowcount > 0
    conn.close()

    return updated


# 7. Delete a customer
def delete_customer(customer_id):

    conn = get_connection()

    cursor = conn.execute("""
        DELETE FROM customers
        WHERE customer_id = ?
    """, (customer_id,))

    conn.commit()
    deleted = cursor.rowcount > 0
    conn.close()

    return deleted


# 8. Get one customer using ID
def get_customer_by_id(customer_id):

    conn = get_connection()

    df = pd.read_sql_query(
        "SELECT * FROM customers WHERE customer_id = ?",
        conn,
        params=(customer_id,)
    )

    conn.close()

    return df


print("CustomerIQ database module loaded successfully!")



# 9. Import dataset customers into SQLite

from pathlib import Path

def import_dataset():

    base_dir = Path(__file__).resolve().parent

    dataset_path = base_dir / "data" / "customer_segments.csv"

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {dataset_path}"
        )

    df = pd.read_csv(dataset_path)
    df.columns = df.columns.str.strip()

    required_columns = [
        "CustomerID",
        "Gender",
        "Age",
        "Annual Income (k$)",
        "Spending Score (1-100)",
        "Cluster"
    ]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(f"Missing column: {column}")

    conn = get_connection()

    try:
        for _, row in df.iterrows():

            conn.execute("""
                INSERT OR IGNORE INTO customers
                (
                    customer_id,
                    name,
                    age,
                    gender,
                    annual_income,
                    spending_score,
                    cluster
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (
                int(row["CustomerID"]),
                f"Customer {int(row['CustomerID'])}",
                int(row["Age"]),
                str(row["Gender"]),
                float(row["Annual Income (k$)"]),
                int(row["Spending Score (1-100)"]),
                int(row["Cluster"])
            ))

        conn.commit()

    finally:
        conn.close()

    print("Dataset import completed!")
    print("Total customers in database:", len(get_customers()))



# 10. Assign segments to existing customers without a cluster

def assign_missing_clusters():

    import model

    conn = get_connection()

    try:
        customers = conn.execute("""
            SELECT customer_id, annual_income, spending_score
            FROM customers
            WHERE cluster IS NULL
        """).fetchall()

        for customer in customers:

            customer_id = customer[0]
            annual_income = customer[1]
            spending_score = customer[2]

            cluster = model.predict_customer(
                annual_income,
                spending_score
            )

            conn.execute("""
                UPDATE customers
                SET cluster = ?
                WHERE customer_id = ?
            """, (int(cluster), customer_id))

        conn.commit()

        print("Missing customer segments assigned:", len(customers))

    finally:
        conn.close()
