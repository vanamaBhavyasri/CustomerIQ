from flask import Flask, request, jsonify,render_template
import database
import model
import pandas as pd


# =================================
# 1. CREATE FLASK APPLICATION
# =================================

app = Flask(__name__)


# 2. INITIALIZE DATABASE

database.import_dataset()

# Assign segments to existing customers
database.assign_missing_clusters()

# =================================
# 3. HOME PAGE AND DASHBOARD PAGE
# =================================

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/dashboard")
def dashboard_page():
    return render_template("dashboard.html")


@app.route("/customers")
def customers_page():
    return render_template("customers.html")

# =================================
# AI PREDICTION PAGE
# =================================

@app.route("/prediction")
def prediction_page():
    return render_template("prediction.html")



# =================================
# CUSTOMER ANALYTICS PAGE
# =================================

@app.route("/analytics")
def analytics_page():
    return render_template("analytics.html")


# CUSTOMER INSIGHTS PAGE

@app.route("/insights")
def insights_page():
    return render_template("insights.html")


# =================================
# 4. GET ALL CUSTOMERS
# =================================

@app.route("/api/customers", methods=["GET"])
def get_all_customers():

    customers = database.get_customers()

    # Replace NaN values with None (JSON null)
    customers = customers.astype(object).where(
        pd.notna(customers), None
    )

    return jsonify(
        customers.to_dict(orient="records")
    )


# =================================
# 5. ADD NEW CUSTOMER WITH AUTO SEGMENT PREDICTION
# =================================

@app.route("/api/customers", methods=["POST"])
def create_customer():

    data = request.get_json(silent=True)

    if not data:
        return jsonify({"error": "Please provide customer details"}), 400

    required_fields = [
        "name",
        "age",
        "gender",
        "annual_income",
        "spending_score"
    ]

    if not all(field in data for field in required_fields):
        return jsonify({"error": "Missing customer details"}), 400

    try:
        name = str(data["name"]).strip()
        age = int(data["age"])
        gender = str(data["gender"]).strip()
        annual_income = float(data["annual_income"])
        spending_score = int(data["spending_score"])

        if not name or not gender:
            return jsonify({"error": "Name and gender are required"}), 400

        if not 1 <= age <= 120:
            return jsonify({"error": "Age must be between 1 and 120"}), 400

        if annual_income <= 0:
            return jsonify({"error": "Income must be positive"}), 400

        if not 1 <= spending_score <= 100:
            return jsonify({"error": "Spending score must be between 1 and 100"}), 400

        # Predict customer segment automatically
        cluster = model.predict_customer(
            annual_income,
            spending_score
        )

        # Save customer details with predicted segment
        customer_id = database.add_customer(
            name,
            age,
            gender,
            annual_income,
            spending_score,
            cluster
        )

        return jsonify({
            "message": "Customer added and segment predicted successfully",
            "customer_id": customer_id,
            "cluster": int(cluster)
        }), 201

    except (ValueError, TypeError):
        return jsonify({"error": "Please enter valid customer details"}), 400

    except FileNotFoundError as error:
        return jsonify({"error": str(error)}), 500



# =================================
# 6. GET CUSTOMER BY ID
# =================================

@app.route("/api/customers/<int:customer_id>", methods=["GET"])
def get_customer(customer_id):

    customer = database.get_customer_by_id(customer_id)

    if customer.empty:
        return jsonify({"error": "Customer not found"}), 404

    return jsonify(
        customer.to_dict(orient="records")[0]
    )



@app.route("/api/customers/<int:customer_id>", methods=["PUT"])
def edit_customer(customer_id):

    data = request.get_json(silent=True)

    if not data:
        return jsonify({"error": "Please provide customer details"}), 400

    required_fields = [
        "name",
        "age",
        "gender",
        "annual_income",
        "spending_score"
    ]

    if not all(field in data for field in required_fields):
        return jsonify({"error": "Missing customer details"}), 400

    try:
        name = str(data["name"]).strip()
        age = int(data["age"])
        gender = str(data["gender"]).strip()
        annual_income = float(data["annual_income"])
        spending_score = int(data["spending_score"])

        # Predict the customer's updated segment
        cluster = model.predict_customer(
            annual_income,
            spending_score
        )

        # Save updated details and predicted segment
        updated = database.update_customer(
            customer_id,
            name,
            age,
            gender,
            annual_income,
            spending_score,
            int(cluster)
        )

        if not updated:
            return jsonify({"error": "Customer not found"}), 404

        return jsonify({
            "message": "Customer updated successfully",
            "cluster": int(cluster)
        })

    except (ValueError, TypeError):
        return jsonify({"error": "Invalid customer details"}), 400

# =================================
# 8. DELETE CUSTOMER
# =================================

@app.route("/api/customers/<int:customer_id>", methods=["DELETE"])
def remove_customer(customer_id):

    deleted = database.delete_customer(customer_id)

    if not deleted:
        return jsonify({"error": "Customer not found"}), 404

    return jsonify({
        "message": "Customer deleted successfully"
    })


# =================================
# 9. PREDICT CUSTOMER SEGMENT
# =================================

@app.route("/api/predict", methods=["POST"])
def predict_segment():

    data = request.get_json(silent=True)

    if not data:
        return jsonify({"error": "Please provide customer details"}), 400

    try:
        annual_income = float(data["annual_income"])
        spending_score = float(data["spending_score"])

        cluster = model.predict_customer(
            annual_income,
            spending_score
        )

        return jsonify({
            "message": "Customer segment predicted successfully",
            "cluster": cluster
        })

    except (KeyError, ValueError, TypeError) as error:
        return jsonify({"error": str(error)}), 400

    except FileNotFoundError as error:
        return jsonify({"error": str(error)}), 500


# =================================
# 10. RUN APPLICATION
# =================================

if __name__ == "__main__":

    print("Starting CustomerIQ Flask Backend...")

    app.run(debug=True)
