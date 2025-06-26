python3 -m venv venv
source venv/bin/activate
python3 -m pip install -r requirements.txt

cd data
git clone git@github.com:hahnec/pala_dataset
cd pala_dataset
python3 -m pip install -r requirements.txt
cd ../..