<script setup>
const sceneRows = [
  { split: 'CORE Bathroom', unsteered: '55.40', official: '99.20', offBest: true, r80: '99.00', r125: '99.20', ourBest: true },
  { split: 'CORE Kitchen', unsteered: '38.00', official: '98.80', offBest: true, r80: '98.40', r125: '98.80', ourBest: true },
  { split: 'CORE Living Room', unsteered: '32.80', official: '97.00', offBest: true, r80: '96.20', r125: '95.40', shortfall: true },
  { split: 'CORE Park', unsteered: '56.28', official: '93.95', r80: '93.95', r125: '96.28', ourBest: true },
  { split: 'CORE Residential', unsteered: '34.86', official: '98.29', offBest: true, r80: '97.71', r125: '96.57', shortfall: true },
  { split: 'CORE Street', unsteered: '46.80', official: '91.20', offBest: true, r80: '90.20', r125: '90.60', shortfall: true },
]

const globalRows = [
  { split: 'CORE Global P@1', unsteered: '43.81', official: '96.44', offBest: true, r80: '95.90', r125: '96.07' },
  { split: 'CORE Global P@5', unsteered: '35.25', official: '95.24', offBest: true, r80: '94.79', r125: '94.84' },
]

const valRows = [
  { split: 'Val. target mass (%)', unsteered: '—', official: '65.93', r80: '—', r125: '69.45', ourBest: true },
  { split: 'Val. mask loss ↓', unsteered: '—', official: '4.517', r80: '—', r125: '4.396', ourBest: true },
]
</script>

<template>
  <div class="repro-evidence">
    <table class="paper-table" aria-label="Course report Table 1: per-scene and global CORE conditional retrieval (%) across 2,390 queries alongside held-out referring segmentation validation across 15,925 pairs">
      <colgroup>
        <col style="width:214px" />
        <col style="width:116px" />
        <col style="width:100px" />
        <col style="width:124px" />
        <col style="width:130px" />
      </colgroup>
      <thead>
        <tr>
          <th>Evaluation split</th>
          <th>Unsteered</th>
          <th>Official</th>
          <th>Ours 80k</th>
          <th><strong>Ours 125k</strong></th>
        </tr>
      </thead>

      <tbody>
        <tr
          v-for="(row, idx) in sceneRows"
          :key="row.split"
          :class="{ 'group-start': idx === 0, 'group-end': idx === sceneRows.length - 1 }"
        >
          <td>{{ row.split }}</td>
          <td class="muted">{{ row.unsteered }}</td>
          <td><b v-if="row.offBest">{{ row.official }}</b><template v-else>{{ row.official }}</template></td>
          <td>{{ row.r80 }}</td>
          <td :class="{ shortfall: row.shortfall }">
            <strong v-if="row.ourBest">{{ row.r125 }}</strong>
            <template v-else>{{ row.r125 }}</template>
          </td>
        </tr>
      </tbody>

      <tbody class="ruled">
        <tr
          v-for="(row, idx) in globalRows"
          :key="row.split"
          :class="{ 'group-start': idx === 0, 'group-end': idx === globalRows.length - 1 }"
        >
          <td><b>{{ row.split }}</b></td>
          <td class="muted">{{ row.unsteered }}</td>
          <td><b>{{ row.official }}</b></td>
          <td>{{ row.r80 }}</td>
          <td><b>{{ row.r125 }}</b></td>
        </tr>
      </tbody>

      <tbody class="ruled val-group">
        <tr
          v-for="(row, idx) in valRows"
          :key="row.split"
          :class="{ 'group-start': idx === 0, 'group-end': idx === valRows.length - 1 }"
        >
          <td>{{ row.split }}</td>
          <td class="muted">{{ row.unsteered }}</td>
          <td>{{ row.official }}</td>
          <td class="muted">{{ row.r80 }}</td>
          <td><strong>{{ row.r125 }}</strong></td>
        </tr>
      </tbody>
    </table>

    <div class="takeaways">
      <div>
        <h2>Indoor and park splits</h2>
        <p>Bathroom and Kitchen match the released model. Park improves by <strong>2.33 pp</strong>.</p>
      </div>

      <div class="after1">
        <h2>Remaining retrieval gaps</h2>
        <p>Street is hardest for both models. Our Living Room score is <em>1.6 pp lower</em>.</p>
      </div>

      <div class="after2">
        <h2>Held-out referring masks</h2>
        <p>Target probability mass reaches <strong>69.5%</strong> vs. 65.9% across 15,925 pairs.</p>
      </div>
    </div>
  </div>
</template>

<style scoped>
.repro-evidence {
  display: grid;
  grid-template-columns: 665px 1fr;
  gap: 30px;
  align-items: center;
  margin-top: 16px;
}
.paper-table {
  width: 100%;
  border-collapse: collapse;
  border-top: 2px solid var(--ink);
  border-bottom: 2px solid var(--ink);
  font-size: 20px;
  line-height: 1.2;
  font-variant-numeric: tabular-nums;
}
.paper-table th,
.paper-table td {
  padding: 4.5px 0;
  text-align: right;
  white-space: nowrap;
}
.paper-table th:first-child,
.paper-table td:first-child {
  text-align: left;
}
.paper-table thead th {
  font-size: 19.5px;
  font-weight: 660;
  padding: 5px 0 7px;
  border-bottom: 1.5px solid var(--ink);
}
.paper-table tbody.ruled {
  border-top: 1.3px solid var(--rule);
}
.paper-table tr.group-start td {
  padding-top: 7px;
}
.paper-table tr.group-end td {
  padding-bottom: 7px;
}
.shortfall,
.val-group {
  transition: color 0.32s ease-out, background-color 0.32s ease-out;
}
:global(.oral:not([data-step="0"]) .repro-evidence td.shortfall) {
  color: var(--rust);
  font-weight: 640;
}
:global(.oral[data-step="2"] .repro-evidence tbody.val-group) {
  background-color: rgba(33, 93, 130, 0.055);
}
.takeaways {
  display: flex;
  flex-direction: column;
  gap: 22px;
}
.takeaways h2 {
  font-size: 23px;
  font-weight: 600;
  line-height: 1.24;
  letter-spacing: -0.02em;
}
.takeaways p {
  margin-top: 5px;
  font-size: 20px;
  line-height: 1.36;
  color: var(--soft);
}
</style>
