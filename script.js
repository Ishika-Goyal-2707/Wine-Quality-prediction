const FEATURE_ORDER = [
  'fixed acidity', 'volatile acidity', 'citric acid', 'residual sugar', 'chlorides',
  'free sulfur dioxide', 'total sulfur dioxide', 'density', 'pH', 'sulphates', 'alcohol'
];

// Dynamically create feature inputs
function makeFeatureInputs() {
  const container = document.getElementById('features');
  container.innerHTML = '';
  FEATURE_ORDER.forEach(f => {
    const div = document.createElement('div');
    div.className = 'field';
    div.innerHTML = `
      <label>${f}</label>
      <input type="number" step="any" id="f_${f}" placeholder="Enter ${f}">
    `;
    container.appendChild(div);
  });
}

// Fetch and render chart
async function fetchChart(wineType) {
  const res = await fetch(`/chart-data/${wineType}`);
  const data = await res.json();
  return data;
}

let chart = null;
async function renderChart(wineType = 'white') {
  const data = await fetchChart(wineType);
  const ctx = document.getElementById('distChart');
  if (chart) chart.destroy();
  chart = new Chart(ctx, {
    type: 'bar',
    data: {
      labels: data.labels,
      datasets: [{
        label: 'Count',
        data: data.values,
        backgroundColor: 'rgba(139, 0, 0, 0.6)'
      }]
    },
    options: { responsive: true }
  });
}

// Prediction
async function predict() {
  const wineType = document.getElementById('wineType').value;
  const payload = { wine_type: wineType };
  FEATURE_ORDER.forEach(f => {
    const val = document.getElementById(`f_${f}`).value;
    payload[f] = val === '' ? 0 : Number(val);
  });

  const res = await fetch('/predict', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload)
  });

  const j = await res.json();
  if (j.prediction !== undefined) {
    document.getElementById('result').innerText = `Prediction: ${j.prediction} / 10`;
  } else {
    document.getElementById('result').innerText = `Error: ${j.error || 'Unknown error'}`;
  }
}

// Initialize page
makeFeatureInputs();
renderChart('white');

document.getElementById('wineType').addEventListener('change', e => renderChart(e.target.value));
document.getElementById('predictBtn').addEventListener('click', predict);
