'use strict';
window.AcademicMapJobs = Object.freeze({
  adminHeaders(token, baseHeaders = {}) {
    const headers = new Headers(baseHeaders || {});
    if (token) headers.set('Authorization', 'Bearer ' + token);
    return headers;
  }
});
