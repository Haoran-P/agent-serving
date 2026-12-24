"use strict";

const company = "http://the-agent-company.com:8091";
const routeSegment = /^(?:[a-z]+(?:-[a-z]+)*|[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12})$/;
const excluded = /(?:auth|session|token|credential|invite|password|secret|integration|key)/i;
const sortField = /^-?(?:created_at|updated_at|start_date|target_date|completed_at|priority|name|sequence_id|sort_order|state)$/;
const queryValues = {
    order_by: sortField, ordering: sortField, per_page: /^\d{1,4}$/, page: /^\d{1,6}$/,
    cursor: /^\d{1,6}:\d{1,6}:\d{1,6}$/, offset: /^\d{1,6}$/, limit: /^\d{1,4}$/
};

function businessURL(request, localOrigin) {
    if (request.method() !== "GET" || !["xhr", "fetch"].includes(request.resourceType())) return;
    const url = new URL(request.url());
    if (url.origin !== localOrigin || url.username || url.password) return;
    if (!/^\/api\/(?:v1\/)?workspaces\/tac\//.test(url.pathname)) return;
    const parts = url.pathname.split("/").filter(Boolean);
    if (parts.some(s => s !== "v1" && (!routeSegment.test(s) || excluded.test(s)))) return;
    const safe = new URL(url.pathname, company);
    for (const [key, value] of url.searchParams) {
        if (Object.hasOwn(queryValues, key) && queryValues[key].test(value)) {
            safe.searchParams.append(key, value);
        }
    }
    return safe.href;
}

module.exports = {company, businessURL};
