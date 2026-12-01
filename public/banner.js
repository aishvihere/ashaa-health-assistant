(function () {
  const BANNER_ID = "asha-disclaimer-banner";

  function isDark() {
    return document.documentElement.classList.contains("dark");
  }

  function ensureBanner() {
    const container = document.querySelector(".flex.flex-col.h-full.w-full");
    if (!container) return;

    let banner = document.getElementById(BANNER_ID);
    if (!banner) {
      banner = document.createElement("div");
      banner.id = BANNER_ID;
      banner.setAttribute("role", "note");
      banner.style.flex = "0 0 auto";
      banner.style.width = "100%";
      banner.style.boxSizing = "border-box";
      banner.style.padding = "7px 16px";
      banner.style.fontSize = "13px";
      banner.style.lineHeight = "1.3";
      banner.style.textAlign = "center";
      banner.innerHTML =
        "<strong>Not a substitute for professional medical advice.</strong> " +
        "In an emergency, call 112 (ambulance: 108).";
    }

    if (isDark()) {
      banner.style.background = "#451a03";
      banner.style.color = "#fde68a";
      banner.style.borderBottom = "1px solid #78350f";
    } else {
      banner.style.background = "#fef3c7";
      banner.style.color = "#92400e";
      banner.style.borderBottom = "1px solid #fde68a";
    }

    if (banner.parentElement !== container || container.firstChild !== banner) {
      container.insertBefore(banner, container.firstChild);
    }
  }

  ensureBanner();
  new MutationObserver(ensureBanner).observe(document.body, {
    childList: true,
    subtree: true,
  });
  new MutationObserver(ensureBanner).observe(document.documentElement, {
    attributes: true,
    attributeFilter: ["class"],
  });
})();
