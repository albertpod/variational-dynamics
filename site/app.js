(() => {
  const PAUSE_D = "M4 2.5h3.4v13H4zM10.6 2.5H14v13h-3.4z";
  const PLAY_D = "M5 2.5v13l11-6.5z";

  // 1. Scroll reveal (.rv)
  const rvs = document.querySelectorAll(".rv");
  if ("IntersectionObserver" in window) {
    const io = new IntersectionObserver(
      (entries) => {
        for (const e of entries) {
          if (e.isIntersecting) {
            e.target.classList.add("in");
            io.unobserve(e.target);
          }
        }
      },
      { threshold: 0.08, rootMargin: "0px 0px -30px 0px" }
    );
    rvs.forEach((el) => io.observe(el));
  } else {
    rvs.forEach((el) => el.classList.add("in"));
  }

  // 2. Floating Explore menu
  const exploreBtn = document.getElementById("exploreBtn");
  const exploreMenu = document.getElementById("exploreMenu");
  if (exploreBtn && exploreMenu) {
    const closeMenu = () => {
      exploreMenu.hidden = true;
      exploreBtn.setAttribute("aria-expanded", "false");
    };
    exploreBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      const next = exploreMenu.hidden;
      exploreMenu.hidden = !next;
      exploreBtn.setAttribute("aria-expanded", String(next));
    });
    exploreMenu.querySelectorAll("a").forEach((a) => a.addEventListener("click", closeMenu));
    document.addEventListener("click", (e) => {
      if (!exploreMenu.hidden && !exploreMenu.contains(e.target) && e.target !== exploreBtn) {
        closeMenu();
      }
    });
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") closeMenu();
    });
  }

  // 3. Hero play/pause button
  const heroV = document.getElementById("heroV");
  const heroBtn = document.getElementById("heroBtn");
  const heroIcon = document.getElementById("heroIcon");
  if (heroV && heroBtn && heroIcon) {
    const syncHero = () => {
      const paused = heroV.paused;
      heroIcon.setAttribute("d", paused ? PLAY_D : PAUSE_D);
      heroBtn.setAttribute("aria-label", paused ? "Play the video" : "Pause the video");
    };
    heroBtn.addEventListener("click", () => {
      if (heroV.paused) heroV.play().catch(() => {});
      else heroV.pause();
      syncHero();
    });
    heroV.addEventListener("play", syncHero);
    heroV.addEventListener("pause", syncHero);
  }

  // 4. Highlights carousel with progress dots
  const hlTrack = document.getElementById("hlTrack");
  const hlPager = document.getElementById("hlPager");
  const hlPlay = document.getElementById("hlPlay");
  const hlPlayIcon = document.getElementById("hlPlayIcon");
  if (hlTrack && hlPager && hlPlay && hlPlayIcon) {
    const slides = Array.from(hlTrack.querySelectorAll(".hcard"));
    let activeIdx = 0;
    let playing = true;
    let elapsed = 0;
    let lastTs = performance.now();

    const dots = slides.map((_, i) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "dot" + (i === 0 ? " on" : "");
      btn.setAttribute("aria-label", `Highlight ${i + 1} of ${slides.length}`);
      btn.innerHTML = "<i></i>";
      btn.addEventListener("click", () => goTo(i, true));
      hlPager.appendChild(btn);
      return btn;
    });

    const syncSlideVideos = () => {
      slides.forEach((sl, idx) => {
        const v = sl.querySelector("video");
        if (!v) return;
        if (idx === activeIdx && playing) v.play().catch(() => {});
        else v.pause();
      });
    };

    const goTo = (idx, scroll) => {
      activeIdx = (idx + slides.length) % slides.length;
      elapsed = 0;
      dots.forEach((d, i) => {
        d.classList.toggle("on", i === activeIdx);
        d.style.setProperty("--p", i === activeIdx ? "0" : "0");
      });
      if (scroll) {
        const target = slides[activeIdx];
        hlTrack.scrollTo({ left: target.offsetLeft - hlTrack.offsetLeft, behavior: "smooth" });
      }
      syncSlideVideos();
    };

    hlTrack.addEventListener(
      "scroll",
      () => {
        const center = hlTrack.scrollLeft + hlTrack.clientWidth * 0.5;
        let best = 0;
        let bestDist = Infinity;
        slides.forEach((s, i) => {
          const sc = s.offsetLeft - hlTrack.offsetLeft + s.clientWidth * 0.5;
          const d = Math.abs(sc - center);
          if (d < bestDist) {
            bestDist = d;
            best = i;
          }
        });
        if (best !== activeIdx) {
          activeIdx = best;
          elapsed = 0;
          dots.forEach((d, i) => {
            d.classList.toggle("on", i === activeIdx);
            d.style.setProperty("--p", "0");
          });
          syncSlideVideos();
        }
      },
      { passive: true }
    );

    hlPlay.addEventListener("click", () => {
      playing = !playing;
      hlPlayIcon.setAttribute("d", playing ? PAUSE_D : PLAY_D);
      hlPlay.setAttribute("aria-label", playing ? "Pause highlights" : "Play highlights");
      lastTs = performance.now();
      syncSlideVideos();
    });

    const tick = (now) => {
      const dt = Math.min(0.1, (now - lastTs) / 1000);
      lastTs = now;
      if (playing) {
        const dwell = parseFloat(slides[activeIdx].dataset.dwell || "6.5");
        elapsed += dt;
        const p = Math.min(1, elapsed / dwell);
        dots[activeIdx].style.setProperty("--p", p.toFixed(3));
        if (elapsed >= dwell) {
          goTo(activeIdx + 1, true);
        }
      }
      requestAnimationFrame(tick);
    };
    syncSlideVideos();
    requestAnimationFrame(tick);
  }

  // 5. Closer Look interactive regime viewer + timeline scrubber + telemetry
  const chipsWrap = document.getElementById("chips");
  const vwDesc = document.getElementById("vwDesc");
  const scrub = document.getElementById("scrub");
  const scrubPlay = document.getElementById("scrubPlay");
  const scrubIcon = document.getElementById("scrubIcon");
  const scrubMode = document.getElementById("scrubMode");
  const scrubTime = document.getElementById("scrubTime");
  const rail = document.getElementById("rail");
  const rfill = document.getElementById("rfill");
  const teleMass = document.getElementById("teleMass");
  const teleErr = document.getElementById("teleErr");

  if (chipsWrap && scrub && scrubPlay && scrubIcon) {
    const chips = Array.from(chipsWrap.querySelectorAll(".chip"));
    const stageVids = Array.from(document.querySelectorAll(".stage .ph.vid video"));
    let currentLayer = "drop";
    let userScrubbing = false;

    const activeVideo = () => stageVids.find((v) => v.dataset.layer === currentLayer);

    const updateDesc = (chip) => {
      const p = chip.querySelector("p");
      if (vwDesc && p) vwDesc.innerHTML = p.innerHTML;
    };

    const getRegimeTelemetry = (layer) => {
      const tdata = window.GANTRY_TELEMETRY;
      if (!tdata) return null;
      if (tdata.regimes && tdata.regimes[layer]) return tdata.regimes[layer];
      if (layer === "drop" && tdata.adaptation) return tdata.adaptation.ours;
      if (layer === "noise" && tdata.caution) return tdata.caution.ours;
      return null;
    };

    const updateTelemetryUI = (v) => {
      if (!v) return;
      const dur = v.duration && Number.isFinite(v.duration) ? v.duration : 4.5;
      const frac = dur > 0 ? Math.min(1, Math.max(0, v.currentTime / dur)) : 0;
      if (!userScrubbing) {
        scrub.max = dur.toFixed(2);
        scrub.value = v.currentTime.toFixed(2);
      }
      if (rfill) rfill.style.setProperty("--f", frac.toFixed(4));
      const simSeconds = frac * 9.0;
      if (scrubTime) scrubTime.textContent = `${simSeconds.toFixed(1)} s`;

      const tr = getRegimeTelemetry(currentLayer);
      if (tr && tr.est_mp && tr.est_mp.length) {
        const idx = Math.min(tr.est_mp.length - 1, Math.floor(frac * tr.est_mp.length));
        if (teleMass) {
          teleMass.innerHTML = `Mass est. <b>${tr.est_mp[idx].toFixed(2)} kg</b> (true ${tr.true_mp[idx].toFixed(2)} kg)`;
        }
        if (teleErr) {
          teleErr.innerHTML = `Tip error <b>${tr.err_cm[idx].toFixed(1)} cm</b> · Swing <b>${tr.swing_deg[idx].toFixed(1)}°</b>`;
        }
      } else {
        const defaults = {
          highgain: ["0.42", "0.3", "19.4"],
          heavy: ["2.25", "0.5", "13.6"],
          drop: ["0.38", "0.4", "27.0"],
          noise: ["0.48", "0.6", "19.7"],
        }[currentLayer] || ["1.00", "0.5", "18.0"];
        if (teleMass) teleMass.innerHTML = `Target mass <b>${defaults[0]} kg</b> (online log-space belief)`;
        if (teleErr) teleErr.innerHTML = `Settling error <b>${defaults[1]} cm</b> · Peak swing <b>${defaults[2]}°</b>`;
      }
    };

    const setLayer = (chip) => {
      currentLayer = chip.dataset.layer || "drop";
      chips.forEach((c) => {
        const on = c === chip;
        if (on) c.setAttribute("data-open", "");
        else c.removeAttribute("data-open");
        const b = c.querySelector("button");
        if (b) b.setAttribute("aria-pressed", String(on));
      });
      if (rail) rail.dataset.shift = chip.dataset.shift || "0";
      if (scrubMode) scrubMode.textContent = chip.dataset.label || "";
      updateDesc(chip);

      stageVids.forEach((v) => {
        const on = v.dataset.layer === currentLayer;
        v.classList.toggle("on", on);
        if (on) {
          v.currentTime = 0;
          v.play().catch(() => {});
          scrubIcon.setAttribute("d", PAUSE_D);
        } else {
          v.pause();
        }
      });
      updateTelemetryUI(activeVideo());
    };

    chips.forEach((chip) => {
      const btn = chip.querySelector("button");
      if (btn) btn.addEventListener("click", () => setLayer(chip));
    });

    scrubPlay.addEventListener("click", () => {
      const v = activeVideo();
      if (!v) return;
      if (v.paused) {
        v.play().catch(() => {});
        scrubIcon.setAttribute("d", PAUSE_D);
        scrubPlay.setAttribute("aria-label", "Pause the video");
      } else {
        v.pause();
        scrubIcon.setAttribute("d", PLAY_D);
        scrubPlay.setAttribute("aria-label", "Play the video");
      }
    });

    scrub.addEventListener("input", () => {
      userScrubbing = true;
      const v = activeVideo();
      if (v) {
        v.currentTime = parseFloat(scrub.value);
        updateTelemetryUI(v);
      }
    });
    scrub.addEventListener("change", () => {
      userScrubbing = false;
    });

    const loopStage = () => {
      updateTelemetryUI(activeVideo());
      requestAnimationFrame(loopStage);
    };
    const initChip = chips.find((c) => c.hasAttribute("data-open")) || chips[0];
    if (initChip) setLayer(initChip);
    requestAnimationFrame(loopStage);
  }

  // 6. Synchronized 2-up ablation comparator
  const cmpLeft = document.getElementById("cmpLeft");
  const cmpRight = document.getElementById("cmpRight");
  const capLeft = document.getElementById("capLeft");
  const capRight = document.getElementById("capRight");
  const fcap = document.getElementById("fcap");
  const fplay = document.getElementById("fplay");
  const fplayIcon = document.getElementById("fplayIcon");
  const fsegBtns = Array.from(document.querySelectorAll(".fseg button"));

  const CMP_MODES = {
    mf: {
      leftSrc: "assets/cmp_drop_mf.mp4",
      rightSrc: "assets/cmp_drop_ours.mp4",
      leftCap: "<b>Endpoint Mean-Field VMP</b> · discards Cov(<i>s<sub>t</sub>, s<sub>t−1</sub></i>)",
      rightCap: "<b>Structured VMP + LR + Epistemic MPC</b> · Ours",
      note: "<b>Errors-in-variables attenuation mistimes anti-sway braking.</b> Retaining the joint state-pair belief lands cleanly inside the 2.0 cm target ring.",
    },
    static: {
      leftSrc: "assets/cmp_drop_static.mp4",
      rightSrc: "assets/cmp_drop_ours.mp4",
      leftCap: "<b>Static-Parameter VMP</b> · no upper transition node",
      rightCap: "<b>Composed Two-Level VMP</b> · Ours",
      note: "<b>Without the upper parameter transition node, beliefs lock onto pre-drop inertia.</b> Recursive port composition re-identifies the 2.15 → 0.38 kg release online.",
    },
    ce: {
      leftSrc: "assets/cmp_fast_ce.mp4",
      rightSrc: "assets/cmp_fast_ours.mp4",
      leftCap: "<b>Certainty-Equivalent MPC</b> · sets <i>U<sub>zz,t</sub></i> = 0",
      rightCap: "<b>Epistemic Uncertainty-Aware MPC</b> · Ours",
      note: "<b>Ignoring parameter variance commands aggressive impulses under uncertain gain.</b> Value-convolved curvature <i>U<sub>uu,t</sub></i>(Ω<sub><i>t</i></sub>, <i>V<sub>θ</sub></i>) damps peak cable sway.",
    },
    raw: {
      leftSrc: "assets/cmp_fast_raw.mp4",
      rightSrc: "assets/cmp_fast_ours.mp4",
      leftCap: "<b>Uncalibrated Raw <i>V<sub>c</sub></i></b> · complete-data precision",
      rightCap: "<b>Linear-Response <i>V</i><sub>LR</sub> = (<i>I</i> − <i>J</i>)<sup>−1</sup><i>V<sub>c</sub></i></b> · Ours",
      note: "<b>Raw conditional VMP underestimates parameter uncertainty under 2× sensor noise.</b> Linear-response calibration preserves responsiveness across the mid-flight shift.",
    },
  };

  if (cmpLeft && cmpRight && fsegBtns.length) {
    let cmpPlaying = true;
    const swapVideo = (v, src) => {
      const s = v.querySelector("source");
      if (s && s.getAttribute("src") !== src) {
        s.setAttribute("src", src);
        v.load();
      }
      v.currentTime = 0;
    };

    fsegBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        const key = btn.dataset.g || "mf";
        const cfg = CMP_MODES[key];
        if (!cfg) return;
        fsegBtns.forEach((b) => b.setAttribute("aria-pressed", String(b === btn)));
        swapVideo(cmpLeft, cfg.leftSrc);
        swapVideo(cmpRight, cfg.rightSrc);
        if (capLeft) capLeft.innerHTML = cfg.leftCap;
        if (capRight) capRight.innerHTML = cfg.rightCap;
        if (fcap) fcap.innerHTML = cfg.note;
        cmpPlaying = true;
        if (fplayIcon) fplayIcon.setAttribute("d", PAUSE_D);
        Promise.all([cmpLeft.play().catch(() => {}), cmpRight.play().catch(() => {})]);
      });
    });

    Promise.all([cmpLeft.play().catch(() => {}), cmpRight.play().catch(() => {})]);

    if (fplay && fplayIcon) {
      fplay.addEventListener("click", () => {
        cmpPlaying = !cmpPlaying;
        fplayIcon.setAttribute("d", cmpPlaying ? PAUSE_D : PLAY_D);
        fplay.setAttribute("aria-label", cmpPlaying ? "Pause comparison videos" : "Play comparison videos");
        if (cmpPlaying) {
          cmpRight.currentTime = cmpLeft.currentTime;
          cmpLeft.play().catch(() => {});
          cmpRight.play().catch(() => {});
        } else {
          cmpLeft.pause();
          cmpRight.pause();
        }
      });
    }
  }

  // 7. Horizontal carousel arrows (.arrows)
  document.querySelectorAll(".arrows").forEach((bar) => {
    const trackId = bar.dataset.for;
    const track = trackId ? document.getElementById(trackId) : null;
    if (!track) return;
    const btns = bar.querySelectorAll(".arrow");
    btns.forEach((b) => {
      b.addEventListener("click", () => {
        const dir = parseInt(b.dataset.dir || "1", 10);
        track.scrollBy({ left: dir * 430, behavior: "smooth" });
      });
    });
  });

  // 8. FAQ Expand All
  const faqAll = document.getElementById("faqAll");
  const faqList = document.getElementById("faqList");
  if (faqAll && faqList) {
    const items = Array.from(faqList.querySelectorAll("details"));
    const syncFaq = () => {
      const allOpen = items.every((d) => d.open);
      faqAll.setAttribute("aria-expanded", String(allOpen));
      faqAll.childNodes[0].textContent = allOpen ? "Collapse all " : "Expand all ";
    };
    faqAll.addEventListener("click", () => {
      const target = !items.every((d) => d.open);
      items.forEach((d) => {
        d.open = target;
      });
      syncFaq();
    });
    items.forEach((d) => d.addEventListener("toggle", syncFaq));
  }

  // 9. BibTeX copy button
  const bibCopy = document.getElementById("bibCopy");
  const bibText = document.getElementById("bibText");
  if (bibCopy && bibText) {
    bibCopy.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(bibText.textContent || "");
        bibCopy.textContent = "Copied";
        setTimeout(() => {
          bibCopy.textContent = "Copy";
        }, 1800);
      } catch {
        bibCopy.textContent = "Select text";
      }
    });
  }
})();
