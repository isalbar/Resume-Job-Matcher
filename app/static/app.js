const state = {
  resumeId: null,
  currentJobId: null,
  interviewSessionId: null,
  skills: [],
};

const el = (id) => document.getElementById(id);

function showError(msg) {
  const box = el("error-box");
  if (!msg) {
    box.classList.add("hidden");
    box.textContent = "";
    return;
  }
  box.textContent = msg;
  box.classList.remove("hidden");
}

function setLoading(isLoading) {
  el("loading-box").classList.toggle("hidden", !isLoading);
}

function parseCsv(value) {
  return value
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean);
}

async function checkHealth() {
  try {
    const res = await fetch("/health");
    const data = await res.json();
    const pill = el("health-pill");
    pill.textContent = data.db ? "DB: connected" : "DB: unavailable";
    if (!data.has_llm_key) {
      el("no-key-banner").classList.remove("hidden");
    }
  } catch {
    el("health-pill").textContent = "API: offline";
  }
}

function renderSkillChips() {
  const container = el("skills-chips");
  container.innerHTML = "";
  state.skills.forEach((skill, idx) => {
    const chip = document.createElement("span");
    chip.className = "chip";
    chip.textContent = skill + " ";
    const btn = document.createElement("button");
    btn.type = "button";
    btn.setAttribute("aria-label", `Remove ${skill}`);
    btn.textContent = "×";
    btn.addEventListener("click", () => {
      state.skills.splice(idx, 1);
      renderSkillChips();
    });
    chip.appendChild(btn);
    container.appendChild(chip);
  });
}

function renderPreferences(prefs) {
  el("pref-remote").checked = Boolean(prefs.remote_only);
  el("pref-locations").value = (prefs.locations || []).join(", ");
  el("pref-never-keywords").value = (prefs.never_keywords || []).join(", ");
  el("pref-never-companies").value = (prefs.never_companies || []).join(", ");
}

function renderProfile(profile) {
  el("profile-section").classList.remove("hidden");
  el("prefs-section").classList.remove("hidden");
  el("planner-section").classList.remove("hidden");
  el("profile-headline").textContent = profile.headline || "Candidate";
  el("profile-seniority").textContent = profile.seniority || "unknown";
  state.skills = [...(profile.skills || [])];
  renderSkillChips();
}

async function loadMatches() {
  if (!state.resumeId) return;
  showError("");
  setLoading(true);
  try {
    const res = await fetch(`/api/resumes/${state.resumeId}/matches?explain=true`);
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || "Failed to fetch matches");
    }
    const data = await res.json();
    renderMatches(data.matches || []);
  } catch (err) {
    showError(err.message);
  } finally {
    setLoading(false);
  }
}

async function sendFeedback(jobId, signal) {
  if (!state.resumeId) return;
  try {
    const res = await fetch("/api/feedback", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ resume_id: state.resumeId, job_id: jobId, signal }),
    });
    if (!res.ok) throw new Error("Feedback failed");
    if (signal === "never_company") {
      const detailRes = await fetch(`/api/resumes/${state.resumeId}`);
      if (detailRes.ok) {
        const detail = await detailRes.json();
        if (detail.preferences) renderPreferences(detail.preferences);
      }
      await loadMatches();
    } else if (signal === "never_job") {
      await loadMatches();
    }
  } catch (err) {
    showError(err.message);
  }
}

function renderEvidenceMap(evidenceMap) {
  const container = el("modal-evidence");
  container.innerHTML = "";
  const reqs = evidenceMap.requirements || [];
  if (!reqs.length) return;

  const heading = document.createElement("h4");
  heading.textContent = "Evidence Map";
  heading.style.margin = "0.5rem 0";
  container.appendChild(heading);

  reqs.forEach((item) => {
    const box = document.createElement("div");
    box.className = "evidence-item";

    const head = document.createElement("div");
    head.className = "evidence-head";
    const reqText = document.createElement("span");
    reqText.textContent = item.requirement;
    const badge = document.createElement("span");
    badge.className = `status-badge status-${item.status}`;
    badge.textContent = item.status.replace("_", " ");
    head.append(reqText, badge);
    box.appendChild(head);

    if (item.resume_quote) {
      const q = document.createElement("div");
      q.className = "evidence-quote";
      q.textContent = `Resume: "${item.resume_quote}"`;
      box.appendChild(q);
    } else {
      const miss = document.createElement("div");
      miss.className = "muted";
      miss.textContent = item.rationale || "No supporting passage found in resume.";
      box.appendChild(miss);
    }
    container.appendChild(box);
  });
}

function renderSimulationResult(sim) {
  const out = el("sim-output");
  const beforePct = Math.round(sim.before_score.total * 100);
  const afterPct = Math.round(sim.after_score.total * 100);
  const deltaPts = (sim.score_delta * 100).toFixed(1);
  const sign = sim.score_delta >= 0 ? "+" : "";

  out.innerHTML = "";
  const summary = document.createElement("p");
  summary.innerHTML =
    `<strong>Estimated fit:</strong> ${beforePct}% → ${afterPct}% ` +
    `(<span class="sim-badge">${sign}${deltaPts} pts · Simulated</span>)`;
  out.appendChild(summary);

  if (sim.improved_requirements && sim.improved_requirements.length) {
    const ul = document.createElement("ul");
    ul.className = "reasons-list";
    sim.improved_requirements.forEach((d) => {
      const li = document.createElement("li");
      li.textContent = `${d.requirement}: ${d.before_status} → ${d.after_status} (simulated)`;
      ul.appendChild(li);
    });
    out.appendChild(ul);
  } else {
    const note = document.createElement("p");
    note.className = "muted";
    note.textContent = sim.explanation;
    out.appendChild(note);
  }
}

async function runSimulation(jobId, addedSkills, completedProject) {
  if (!state.resumeId || !jobId) return;
  const out = el("sim-output");
  out.innerHTML = '<p class="muted">Simulating impact…</p>';
  try {
    const res = await fetch(`/api/resumes/${state.resumeId}/simulate`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        job_id: jobId,
        added_skills: addedSkills,
        completed_project: completedProject || null,
      }),
    });
    if (!res.ok) throw new Error("Simulation failed");
    renderSimulationResult(await res.json());
  } catch (err) {
    out.innerHTML = "";
    showError(err.message);
  }
}

async function openJobModal(jobId, prefillSkills = []) {
  try {
    state.currentJobId = jobId;
    const res = await fetch(`/api/jobs/${jobId}`);
    if (!res.ok) throw new Error("Failed to load job details");
    const job = await res.json();
    el("modal-title").textContent = `${job.title} — ${job.company}`;
    el("modal-meta").textContent = `${job.location || "Remote"} · ${job.seniority}`;
    el("modal-description").textContent = job.description || "";
    el("sim-skills-input").value = prefillSkills.join(", ");
    el("sim-project-input").value = "";
    el("sim-output").innerHTML = "";
    el("coach-questions").innerHTML = "";
    state.interviewSessionId = null;
    const evContainer = el("modal-evidence");
    evContainer.innerHTML = "";
    const link = el("modal-link");
    if (job.url) {
      link.href = job.url;
      link.classList.remove("hidden");
    } else {
      link.classList.add("hidden");
    }
    el("job-modal").showModal();

    if (state.resumeId) {
      evContainer.innerHTML = '<p class="muted">Mapping requirements to resume evidence…</p>';
      const evRes = await fetch(`/api/resumes/${state.resumeId}/jobs/${jobId}/evidence`);
      if (evRes.ok) {
        renderEvidenceMap(await evRes.json());
      } else {
        evContainer.innerHTML = "";
      }
    }
  } catch (err) {
    showError(err.message);
  }
}

function renderMatches(matches) {
  const list = el("matches-list");
  el("matches-count").textContent = `${matches.length} match(es)`;
  list.innerHTML = "";

  if (!matches.length) {
    list.innerHTML = '<p class="empty-state">No matching jobs found with current filters.</p>';
    return;
  }

  matches.forEach((m) => {
    const card = document.createElement("article");
    card.className = "match-card";

    const top = document.createElement("div");
    top.className = "match-top";

    const titleWrap = document.createElement("div");
    const h3 = document.createElement("h3");
    h3.className = "match-title";
    const titleBtn = document.createElement("button");
    titleBtn.type = "button";
    titleBtn.textContent = m.job.title;
    titleBtn.addEventListener("click", () => openJobModal(m.job.id));
    h3.appendChild(titleBtn);

    const meta = document.createElement("p");
    meta.className = "muted";
    meta.textContent = `${m.job.company} · ${m.job.location || "Remote"} · ${m.job.seniority}`;
    titleWrap.append(h3, meta);

    const badge = document.createElement("span");
    badge.className = "score-badge";
    badge.textContent = `${Math.round(m.score.total * 100)}% fit`;
    top.append(titleWrap, badge);

    const bar = document.createElement("div");
    bar.className = "breakdown-bar";
    bar.innerHTML = `
      <span class="seg-sem" style="width:${Math.round(m.score.semantic * 55)}%"></span>
      <span class="seg-skill" style="width:${Math.round(m.score.skills * 25)}%"></span>
      <span class="seg-sen" style="width:${Math.round(m.score.seniority * 10)}%"></span>
      <span class="seg-rec" style="width:${Math.round(m.score.recency * 10)}%"></span>
    `;

    const legend = document.createElement("div");
    legend.className = "breakdown-legend";
    legend.textContent =
      `Semantic ${m.score.semantic.toFixed(2)} · Skills ${m.score.skills.toFixed(2)} · ` +
      `Seniority ${m.score.seniority.toFixed(2)} · Recency ${m.score.recency.toFixed(2)}`;

    const chips = document.createElement("div");
    chips.className = "chips";
    (m.matched_skills || []).forEach((s) => {
      const c = document.createElement("span");
      c.className = "chip chip-match";
      c.textContent = `✓ ${s}`;
      chips.appendChild(c);
    });
    (m.missing_skills || []).slice(0, 6).forEach((s) => {
      const c = document.createElement("span");
      c.className = "chip chip-miss";
      c.textContent = `+ ${s}`;
      chips.appendChild(c);
    });

    card.append(top, bar, legend, chips);

    if (m.explanation && (m.explanation.reasons || []).length) {
      const ul = document.createElement("ul");
      ul.className = "reasons-list";
      m.explanation.reasons.forEach((r) => {
        const li = document.createElement("li");
        li.textContent = r.claim + " ";
        const quote = document.createElement("span");
        quote.className = "evidence-quote";
        quote.textContent = `"${r.evidence}" (${r.source})`;
        li.appendChild(quote);
        ul.appendChild(li);
      });
      card.appendChild(ul);
    }

    const fbRow = document.createElement("div");
    fbRow.className = "feedback-row";
    const evBtn = document.createElement("button");
    evBtn.type = "button";
    evBtn.className = "btn btn-secondary";
    evBtn.textContent = "Evidence & Simulate";
    evBtn.addEventListener("click", () => openJobModal(m.job.id, m.missing_skills || []));
    fbRow.appendChild(evBtn);
    [
      ["👍 Good match", "up"],
      ["👎 Weak match", "down"],
      ["Never this company", "never_company"],
      ["Not for me", "never_job"],
    ].forEach(([label, sig]) => {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "btn btn-secondary";
      b.textContent = label;
      b.addEventListener("click", () => sendFeedback(m.job.id, sig));
      fbRow.appendChild(b);
    });
    card.appendChild(fbRow);

    list.appendChild(card);
  });
}

el("upload-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const fileInput = el("resume-file");
  if (!fileInput.files.length) return;
  showError("");
  el("upload-status").textContent = "Uploading and profiling…";
  const formData = new FormData();
  formData.append("file", fileInput.files[0]);

  try {
    const res = await fetch("/api/resumes", { method: "POST", body: formData });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || "Upload failed");
    }
    const data = await res.json();
    state.resumeId = data.resume_id;
    renderProfile(data.profile);
    el("upload-status").textContent = `Saved as resume #${state.resumeId}.`;
    await loadMatches();
  } catch (err) {
    el("upload-status").textContent = "";
    showError(err.message);
  }
});

el("add-skill-btn").addEventListener("click", () => {
  const input = el("new-skill-input");
  const val = input.value.trim();
  if (val && !state.skills.includes(val.toLowerCase())) {
    state.skills.push(val.toLowerCase());
    renderSkillChips();
  }
  input.value = "";
});

el("save-skills-btn").addEventListener("click", async () => {
  if (!state.resumeId) return;
  showError("");
  try {
    const res = await fetch(`/api/resumes/${state.resumeId}/skills`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ skills: state.skills }),
    });
    if (!res.ok) throw new Error("Failed to save skills");
    const data = await res.json();
    renderProfile(data.profile);
    await loadMatches();
  } catch (err) {
    showError(err.message);
  }
});

el("prefs-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  if (!state.resumeId) return;
  showError("");
  el("prefs-status").textContent = "Saving preferences…";
  const payload = {
    resume_id: state.resumeId,
    remote_only: el("pref-remote").checked,
    locations: parseCsv(el("pref-locations").value),
    never_keywords: parseCsv(el("pref-never-keywords").value),
    never_companies: parseCsv(el("pref-never-companies").value),
  };
  try {
    const res = await fetch(`/api/resumes/${state.resumeId}/preferences`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!res.ok) throw new Error("Failed to save preferences");
    el("prefs-status").textContent = "Preferences updated.";
    await loadMatches();
  } catch (err) {
    el("prefs-status").textContent = "";
    showError(err.message);
  }
});

el("modal-close").addEventListener("click", () => el("job-modal").close());

el("sim-run-btn").addEventListener("click", () => {
  const skills = parseCsv(el("sim-skills-input").value);
  const project = el("sim-project-input").value.trim();
  runSimulation(state.currentJobId, skills, project);
});

function renderCoachFeedback(container, fb) {
  container.innerHTML = "";
  const score = document.createElement("p");
  score.innerHTML = `<strong>Score: ${fb.score}/100</strong>`;
  container.appendChild(score);

  if (fb.strengths && fb.strengths.length) {
    const s = document.createElement("p");
    s.className = "muted";
    s.textContent = "Strengths: " + fb.strengths.join(" ");
    container.appendChild(s);
  }
  if (fb.missing_points && fb.missing_points.length) {
    const m = document.createElement("p");
    m.className = "muted";
    m.textContent = "Improve: " + fb.missing_points.join(" ");
    container.appendChild(m);
  }
  if (fb.suggested_improvement) {
    const tip = document.createElement("p");
    tip.textContent = "Tip: " + fb.suggested_improvement;
    container.appendChild(tip);
  }
}

function renderInterviewSession(session) {
  state.interviewSessionId = session.session_id;
  const wrap = el("coach-questions");
  wrap.innerHTML = "";
  (session.questions || []).forEach((q) => {
    const card = document.createElement("div");
    card.className = "coach-q-card";

    const head = document.createElement("div");
    head.className = "evidence-head";
    const label = document.createElement("span");
    label.textContent = q.question;
    const tag = document.createElement("span");
    tag.className = `status-badge ${
      q.focus_type === "evidence_deep_dive" ? "status-supported" : "status-unverified"
    }`;
    tag.textContent = q.focus_type === "evidence_deep_dive" ? "Resume Evidence" : "Gap Probe";
    head.append(label, tag);
    card.appendChild(head);

    if (q.resume_quote) {
      const quote = document.createElement("div");
      quote.className = "evidence-quote";
      quote.textContent = `Resume: "${q.resume_quote}"`;
      card.appendChild(quote);
    }

    const ta = document.createElement("textarea");
    ta.placeholder = "Draft your answer (include Situation, Action, and measurable Result)…";
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "btn btn-secondary";
    btn.textContent = "Evaluate Answer";
    const fbBox = document.createElement("div");
    fbBox.className = "sim-output";

    btn.addEventListener("click", async () => {
      const answerText = ta.value.trim();
      if (!answerText || !state.interviewSessionId) return;
      fbBox.innerHTML = '<p class="muted">Evaluating answer…</p>';
      try {
        const res = await fetch(`/api/interview/${state.interviewSessionId}/answer`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ question_id: q.id, answer_text: answerText }),
        });
        if (!res.ok) throw new Error("Failed to evaluate answer");
        renderCoachFeedback(fbBox, await res.json());
      } catch (err) {
        fbBox.innerHTML = "";
        showError(err.message);
      }
    });

    card.append(ta, btn, fbBox);
    wrap.appendChild(card);
  });
}

el("coach-start-btn").addEventListener("click", async () => {
  if (!state.resumeId || !state.currentJobId) return;
  const wrap = el("coach-questions");
  wrap.innerHTML = '<p class="muted">Generating grounded practice questions…</p>';
  try {
    const res = await fetch(
      `/api/resumes/${state.resumeId}/jobs/${state.currentJobId}/interview`,
      { method: "POST" }
    );
    if (!res.ok) throw new Error("Failed to generate interview questions");
    renderInterviewSession(await res.json());
  } catch (err) {
    wrap.innerHTML = "";
    showError(err.message);
  }
});

el("nl-pref-btn").addEventListener("click", async () => {
  if (!state.resumeId) return;
  const input = el("nl-pref-input");
  const text = input.value.trim();
  if (!text) return;
  showError("");
  el("prefs-status").textContent = "Parsing preference note…";
  try {
    const res = await fetch(`/api/resumes/${state.resumeId}/preferences/natural`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });
    if (!res.ok) throw new Error("Failed to apply natural-language preference");
    const data = await res.json();
    el("prefs-status").textContent = data.message || "";
    if (data.preferences) renderPreferences(data.preferences);
    if (data.applied) {
      input.value = "";
      await loadMatches();
    }
  } catch (err) {
    el("prefs-status").textContent = "";
    showError(err.message);
  }
});

function renderProjectPlan(plan) {
  const out = el("planner-output");
  out.innerHTML = "";
  const projects = plan.projects || [];
  if (!projects.length) {
    out.innerHTML = '<p class="muted">No unverified skill gaps detected for your top matches.</p>';
    return;
  }

  projects.forEach((proj) => {
    const card = document.createElement("article");
    card.className = "project-card";

    const head = document.createElement("div");
    head.className = "match-top";
    const title = document.createElement("h3");
    title.className = "match-title";
    title.textContent = proj.title;
    const effort = document.createElement("span");
    effort.className = "effort-badge";
    effort.textContent = proj.estimated_effort;
    head.append(title, effort);

    const summary = document.createElement("p");
    summary.textContent = proj.summary;

    const chips = document.createElement("div");
    chips.className = "chips";
    (proj.target_skills || []).forEach((s) => {
      const c = document.createElement("span");
      c.className = "chip";
      c.textContent = s;
      chips.appendChild(c);
    });

    const deliv = document.createElement("ul");
    deliv.className = "reasons-list";
    (proj.deliverables || []).forEach((d) => {
      const li = document.createElement("li");
      li.textContent = d;
      deliv.appendChild(li);
    });

    card.append(head, summary, chips, deliv);

    if (proj.target_job_ids && proj.target_job_ids.length) {
      const simBtn = document.createElement("button");
      simBtn.type = "button";
      simBtn.className = "btn btn-secondary";
      simBtn.textContent = "Simulate this project";
      simBtn.addEventListener("click", async () => {
        await openJobModal(proj.target_job_ids[0], proj.target_skills || []);
        el("sim-project-input").value = proj.title;
        await runSimulation(proj.target_job_ids[0], proj.target_skills || [], proj.title);
      });
      card.appendChild(simBtn);
    }

    out.appendChild(card);
  });
}

el("generate-plan-btn").addEventListener("click", async () => {
  if (!state.resumeId) return;
  showError("");
  const out = el("planner-output");
  out.innerHTML = '<p class="muted">Building personalized project plan…</p>';
  try {
    const res = await fetch(`/api/resumes/${state.resumeId}/projects/plan`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({}),
    });
    if (!res.ok) throw new Error("Failed to generate project plan");
    renderProjectPlan(await res.json());
  } catch (err) {
    out.innerHTML = "";
    showError(err.message);
  }
});

checkHealth();
