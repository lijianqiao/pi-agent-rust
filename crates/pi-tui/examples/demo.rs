//! Interactive demo: an editor whose submissions are echoed back as rendered Markdown.
//!
//! Run with `cargo run -p pi-tui --example demo`. Type Markdown, press Enter to submit
//! (Shift+Enter / Ctrl+J for a newline, `/` for slash commands, `@` for file search),
//! `/quit` or Ctrl+C to exit.

use std::time::Duration;

use pi_tui::style::{Color, Style};
use pi_tui::{
    shared, CombinedAutocompleteProvider, ComponentRef, Editor, EditorEvent, EditorOptions,
    EditorTheme, Key, Markdown, MarkdownTheme, ProcessTerminal, SelectListTheme, SlashCommand,
    Spacer, Text, Tui,
};

fn main() -> std::io::Result<()> {
    let mut tui = Tui::new(Box::new(ProcessTerminal::new()));

    let header = shared(Text::new(
        Style::new()
            .fg(Color::CYAN)
            .bold()
            .apply("pi-tui demo — Enter submits, /quit or Ctrl+C exits"),
        1,
        0,
    ));
    let history = shared(pi_tui::Container::new());

    let theme = EditorTheme {
        border_color: Style::new().fg(Color::GRAY).to_fn(),
        select_list: SelectListTheme {
            selected_prefix: Style::new().fg(Color::CYAN).to_fn(),
            selected_text: Style::new().fg(Color::CYAN).bold().to_fn(),
            description: Style::new().fg(Color::GRAY).to_fn(),
            scroll_info: Style::new().dim().to_fn(),
            no_match: Style::new().dim().to_fn(),
        },
    };
    let mut editor = Editor::new(
        theme,
        EditorOptions {
            padding_x: 1,
            autocomplete_max_visible: 6,
        },
    );
    editor.set_size_handle(tui.size_handle());
    let cwd = std::env::current_dir().unwrap_or_else(|_| ".".into());
    editor.set_autocomplete_provider(Box::new(CombinedAutocompleteProvider::new(
        vec![
            SlashCommand::new("clear").with_description("Clear the transcript"),
            SlashCommand::new("quit").with_description("Exit the demo"),
        ],
        cwd,
    )));
    let editor = shared(editor);

    tui.add_child(header.clone());
    tui.add_child(shared(Spacer::new(1)));
    tui.add_child(history.clone());
    tui.add_child(editor.clone());
    let editor_ref: ComponentRef = editor.clone();
    tui.set_focus(Some(editor_ref));
    tui.start()?;

    let md_theme = MarkdownTheme::default();
    loop {
        // Ctrl+C exits: intercept it before the editor sees it.
        let mut quit = false;
        while let Some(event) = tui
            .terminal_mut()
            .poll_event(Some(Duration::from_millis(50)))
        {
            if let pi_tui::TerminalEvent::Input(key) = &event {
                if key.matches("ctrl+c") && !editor.borrow().is_showing_autocomplete() {
                    quit = true;
                    break;
                }
            }
            tui.handle_event(event);
        }
        if quit {
            break;
        }

        let events = editor.borrow_mut().take_events();
        for EditorEvent::Submit(text) in events {
            match text.trim() {
                "" => {}
                "/quit" => quit = true,
                "/clear" => history.borrow_mut().clear(),
                _ => {
                    editor.borrow_mut().add_to_history(&text);
                    let mut h = history.borrow_mut();
                    h.add_child(shared(Text::new(
                        Style::new().fg(Color::GREEN).apply(&format!("> {text}")),
                        1,
                        0,
                    )));
                    h.add_child(shared(Markdown::new(text.clone(), 1, 0, md_theme.clone())));
                    h.add_child(shared(Spacer::new(1)));
                }
            }
            tui.request_render();
        }
        if quit {
            break;
        }
        tui.render_if_needed();
    }

    tui.stop();
    let _ = Key::new("");
    Ok(())
}
