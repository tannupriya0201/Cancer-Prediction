from flask import Flask,request,render_template_string
import joblib
app = Flask(__name__)
model = joblib.load("model.pkl")

FIELDS= ["mean radius","mean texture","mean perimeter","mean area","mean smoothness"]
PAGE = """
<h2> Cancer Prediction (Educational)</h2>
<form method="POST">
{% for f in fields %}
   <p>{{f}}:
   <input name="{{f}}"  type ="number" step = "any" min = "0" required></p>
{% endfor %}
<button>Predict</button>
</form>
{% if result %}<h3>{{result}}</h3>{%endif%}
"""
@app.route("/",methods=["GET","POST"])
def home():
    result = None
    if request.method == "POST":
        vals= [float(request.form.get(f)) for f in FIELDS]
        pred = model.predict([vals])[0]
        if pred ==1:
         result = "benign"
        else: 
           result = "malignant"
    return render_template_string(PAGE, fields=FIELDS, result=result)
if __name__ == "__main__":
    app.run(debug=True)