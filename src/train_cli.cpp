#include "cli.hpp"
#include "ppr/training.hpp"

#include <cstdlib>
#include <iostream>
#include <limits>
#include <string_view>

namespace {

void json_status(const ppr::TrainingStatus & job) {
    auto & out = std::cout;
    out << "{\"job\":";
    ppr::json_string(out, job.id);
    out << ",\"state\":";
    ppr::json_string(out, job.state);
    out << ",\"base\":";
    ppr::json_string(out, job.base);
    out << ",\"artifact\":";
    ppr::json_string(out, job.artifact);
    out << ",\"selected\":" << job.selected << ",\"steps\":" << job.processed_steps
        << ",\"supervised_targets\":" << job.observed_targets << ",\"attempts\":" << job.attempts
        << ",\"loss\":" << job.last_loss << "}\n";
}

double real(const char * value) {
    char * end;
    const auto parsed = std::strtod(value, &end);
    if (end == value || *end) {
        throw std::invalid_argument("expected a numeric value");
    }
    return parsed;
}

void use() {
    std::cerr << "Usage: ppr-train MODEL VERIFIED_ROUTE_MODEL_ID STORE COMMAND [ARGS]\n"
        "  admit JOB SCOPE auto|manual|external MAX_WINDOWS LEARNING_RATE [BASE|- [FIRST END]]\n"
        "  run JOB STEPS (save the candidate as paused after at most STEPS)\n"
        "  tick AUTO_JOB SCOPE MAX_WINDOWS LEARNING_RATE\n"
        "  pin STREAM 0|1\n"
        "  status JOB | cancel JOB | restart JOB | finish JOB [early]\n"
        "  evaluate JOB CANDIDATES MIN_HOLDOUT_GROUPS MIN_RECALL\n"
        "  activate JOB | rollback | active | lock 0|1 | weights ARTIFACT\n";
}

} // namespace

int main(int argc, char ** argv) {
    if (argc < 5) {
        use();
        return 2;
    }
    try {
        const auto source = ppr::ExpertSource::open(argv[1]);
        ppr::RouteLayout layout{argv[2], std::vector<std::size_t>(source->layers(), source->experts()),
                               std::vector<std::size_t>(source->layers(), source->top_k())};
        ppr::TrainingStore store(argv[3], {std::move(layout)});
        // This command is an explicit independent training window. The caller
        // holds the store's writer lease, including between individual steps.
        ppr::TrainingControl control(std::chrono::seconds(0), std::chrono::seconds(0));
        const std::string_view command = argv[4];
        if (command == "admit" && (argc == 10 || argc == 11 || argc == 13)) {
            ppr::TrainingSelection selection;
            selection.id = argv[5];
            selection.scope = argv[6];
            const std::string_view mode = argv[7];
            if (mode != "auto" && mode != "manual" && mode != "external") {
                throw std::invalid_argument("unknown training mode");
            }
            selection.mode = mode == "auto" ? ppr::TrainingMode::automatic :
                mode == "manual" ? ppr::TrainingMode::manual : ppr::TrainingMode::external;
            selection.maximum_windows = ppr::parse_integer<std::size_t>(argv[8]);
            selection.learning_rate = static_cast<float>(real(argv[9]));
            if (argc >= 11 && std::string_view(argv[10]) != "-") {
                selection.base = argv[10];
            }
            if (argc == 13) {
                selection.first_target = ppr::parse_integer<std::size_t>(argv[11]);
                selection.end_target = ppr::parse_integer<std::size_t>(argv[12]);
            }
            json_status(store.admit(selection));
        } else if (command == "tick" && argc == 9) {
            ppr::TrainingSelection recipe;
            recipe.id = argv[5];
            recipe.scope = argv[6];
            recipe.maximum_windows = ppr::parse_integer<std::size_t>(argv[7]);
            recipe.learning_rate = static_cast<float>(real(argv[8]));
            store.schedule(recipe, control);
            const auto job = store.run_next(control);
            if (!job) {
                std::cout << "null\n";
            } else if (job->processed_steps == job->selected && job->observed_targets) {
                json_status(store.finish(job->id));
            } else {
                json_status(store.pause(job->id));
            }
        } else if (command == "pin" && argc == 7 &&
                   (std::string_view(argv[6]) == "0" || std::string_view(argv[6]) == "1")) {
            if (!store.pin_stream(argv[5], std::string_view(argv[6]) == "1")) {
                throw std::invalid_argument("unknown route stream");
            }
        } else if (command == "run" && argc == 7) {
            auto last = store.status(argv[5]);
            const auto steps = ppr::parse_integer<std::size_t>(argv[6]);
            if (!steps || steps > 1024) {
                throw std::invalid_argument("invalid number of training steps");
            }
            for (std::size_t i = 0; i < steps; ++i) {
                const auto next = store.step(argv[5], control);
                if (next.processed_steps == last.processed_steps) {
                    break;
                }
                last = next;
            }
            json_status(store.pause(argv[5]));
        } else if (command == "status" && argc == 6) {
            json_status(store.status(argv[5]));
        } else if (command == "cancel" && argc == 6) {
            json_status(store.cancel(argv[5]));
        } else if (command == "restart" && argc == 6) {
            json_status(store.restart(argv[5]));
        } else if (command == "finish" && (argc == 6 || (argc == 7 && std::string_view(argv[6]) == "early"))) {
            json_status(store.finish(argv[5], argc == 7));
        } else if (command == "evaluate" && argc == 9) {
            const auto evaluation = store.evaluate(argv[5], ppr::parse_integer<std::size_t>(argv[6]),
                ppr::parse_integer<std::size_t>(argv[7]), real(argv[8]));
            std::cout << "{\"windows\":" << evaluation.windows << ",\"holdout_groups\":" << evaluation.groups
                      << ",\"targets\":" << evaluation.targets << ",\"recall\":" << evaluation.recall
                      << ",\"traditional_recall\":" << evaluation.traditional_recall << ",\"active_recall\":";
            if (evaluation.active_compared) {
                std::cout << evaluation.active_recall;
            } else {
                std::cout << "null";
            }
            std::cout << ",\"independent\":" << (evaluation.independent ? "true" : "false")
                      << ",\"eligible\":" << (evaluation.eligible ? "true" : "false") << "}\n";
        } else if ((command == "activate" && argc == 6) || (command == "rollback" && argc == 5)) {
            const auto changed = command == "activate" ? store.activate(argv[5], control) : store.rollback(control);
            std::cout << "{\"accepted\":" << (changed ? "true" : "false") << ",\"active\":";
            ppr::json_string(std::cout, store.active());
            std::cout << "}\n";
            return changed ? 0 : 1;
        } else if (command == "active" && argc == 5) {
            ppr::json_string(std::cout, store.active());
            std::cout << '\n';
        } else if (command == "lock" && argc == 6 &&
                   (std::string_view(argv[5]) == "0" || std::string_view(argv[5]) == "1")) {
            store.lock_active(std::string_view(argv[5]) == "1");
        } else if (command == "weights" && argc == 6) {
            std::cout << store.weights(argv[5]).string() << '\n';
        } else {
            use();
            return 2;
        }
        return 0;
    } catch (const ppr::Error & error) {
        ppr::write_error(std::cerr, error);
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
    }
    return 1;
}
