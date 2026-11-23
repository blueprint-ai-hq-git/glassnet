package com.glassnet.math1;

import android.app.Activity;
import android.graphics.Color;
import android.os.Bundle;
import android.webkit.WebSettings;
import android.webkit.WebView;

/** GlassNet Math-1: the whole model runs inside this WebView. No network, no server, no permissions. */
public class MainActivity extends Activity {
    private WebView wv;

    @Override
    protected void onCreate(Bundle saved) {
        super.onCreate(saved);
        wv = new WebView(this);
        WebSettings s = wv.getSettings();
        s.setJavaScriptEnabled(true);
        s.setDomStorageEnabled(true);
        s.setAllowFileAccess(true);
        s.setAllowContentAccess(true);
        wv.setBackgroundColor(Color.parseColor("#0b0d10"));
        wv.loadUrl("file:///android_asset/index.html");
        setContentView(wv);
    }

    @Override
    public void onBackPressed() {
        if (wv != null && wv.canGoBack()) wv.goBack(); else super.onBackPressed();
    }
}
