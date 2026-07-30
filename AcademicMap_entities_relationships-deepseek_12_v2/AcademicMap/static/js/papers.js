'use strict';
window.AcademicMapPapers = Object.freeze({
  renderEvidence(records, esc) {
    if (!Array.isArray(records) || records.length === 0) return '<span class="muted">-</span>';
    return records.map(record => {
      const span = record.evidence_span || record;
      const sentence = span.sentence_text || span.text || '';
      const status = record.evidence_status || record.status || (span.exact_match ? 'verified_exact' : 'unverified');
      const field = span.source_field || span.field || '-';
      return '<div class="evidence-record"><strong>' + esc(status) + '</strong> · ' + esc(field) + '<br>' + esc(sentence) + '</div>';
    }).join('');
  }
});
