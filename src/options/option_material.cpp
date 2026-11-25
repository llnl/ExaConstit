#include "options/option_parser_v2.hpp"
#include "options/option_util.hpp"

#include "ECMech_cases.h"
#include "ECMech_const.h"

#include <algorithm>
#include <cctype>
#include <iostream>
#include <sstream>

namespace {
/// Lower-case copy of an option string, so keyword values are case-insensitive
std::string ToLower(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return value;
}
} // namespace

GrainInfo GrainInfo::from_toml(const toml::value& toml_input) {
    GrainInfo info;

    if (toml_input.contains("orientation_file")) {
        info.orientation_file = toml::find<std::string>(toml_input, "orientation_file");
    } else if (toml_input.contains("ori_floc")) {
        info.orientation_file = toml::find<std::string>(toml_input, "ori_floc");
    }

    if (toml_input.contains("ori_state_var_loc")) {
        info.ori_state_var_loc = toml::find<int>(toml_input, "ori_state_var_loc");
    }

    const bool has_ori_stride = toml_input.contains("ori_stride");
    if (has_ori_stride) {
        info.ori_stride = toml::find<int>(toml_input, "ori_stride");
    }

    if (toml_input.contains("ori_type")) {
        info.ori_type = string_to_ori_type(toml::find<std::string>(toml_input, "ori_type"));
    }

    if (!has_ori_stride) {
        if (info.ori_type == OriType::QUAT) {
            info.ori_stride = 4;
        } else if (info.ori_type == OriType::EULER) {
            info.ori_stride = 3;
        }
    }

    if (toml_input.contains("num_grains")) {
        info.num_grains = toml::find<int>(toml_input, "num_grains");
    }

    if (toml_input.contains("grain_file")) {
        info.grain_file = toml::find<std::string>(toml_input, "grain_file");
    } else if (toml_input.contains("grain_floc")) {
        info.grain_file = toml::find<std::string>(toml_input, "grain_floc");
    }

    return info;
}

MaterialProperties MaterialProperties::from_toml(const toml::value& toml_input) {
    MaterialProperties props;

    if (toml_input.contains("floc")) {
        props.properties_file = toml::find<std::string>(toml_input, "floc");
    }

    if (toml_input.contains("num_props")) {
        props.num_props = toml::find<int>(toml_input, "num_props");
    }

    if (toml_input.contains("values")) {
        props.properties = toml::find<std::vector<double>>(toml_input, "values");
    } else if (!props.properties_file.empty() && props.num_props > 0) {
        // Load properties from file if specified and not already loaded
        try {
            props.properties = load_vector_from_file(props.properties_file, props.num_props);
        } catch (const std::exception& e) {
            WARNING_0_OPT(e.what());
        }
    }
    return props;
}

void read_user_function_key(const toml::value& toml_input,
                            const std::string& key,
                            std::string& function_name,
                            UserFactoryOptions& factory) {
    if (!toml_input.contains(key)) {
        return;
    }
    const auto& value = toml::find(toml_input, key);
    if (!value.is_table()) {
        function_name = toml::get<std::string>(value);
        return;
    }
    for (const auto& [table_key, table_value] : value.as_table()) {
        (void)table_value;
        if (table_key != "factory" && table_key != "variant") {
            throw std::runtime_error(key + " table has an unknown key '" + table_key +
                                     "'; it takes factory and variant");
        }
    }
    if (!value.contains("factory")) {
        throw std::runtime_error(key + " table needs factory = \"<factory function name>\"");
    }
    factory.factory = toml::find<std::string>(value, "factory");
    if (factory.factory.empty()) {
        throw std::runtime_error(key + " table has an empty factory name");
    }
    if (value.contains("variant")) {
        factory.variant = toml::find<std::string>(value, "variant");
    }
}

StateVariables StateVariables::from_toml(const toml::value& toml_input, bool read_state_file) {
    StateVariables vars;

    if (toml_input.contains("floc")) {
        vars.state_file = toml::find<std::string>(toml_input, "floc");
    }

    if (toml_input.contains("num_vars") || toml_input.contains("num_state_vars")) {
        // Support both "num_vars" and "num_state_vars" for backward compatibility
        const auto& key = toml_input.contains("num_vars") ? "num_vars" : "num_state_vars";
        vars.num_vars = toml::find<int>(toml_input, key);
    }

    if (toml_input.contains("library_path")) {
        vars.library_path = toml::find<std::string>(toml_input, "library_path");
    }

    read_user_function_key(
        toml_input, "register_function", vars.register_function, vars.register_factory);
    read_user_function_key(
        toml_input, "initialize_function", vars.initialize_function, vars.initialize_factory);

    if (toml_input.contains("values")) {
        vars.initial_values = toml::find<std::vector<double>>(toml_input, "values");
    } else if (read_state_file && !vars.state_file.empty() && vars.num_vars > 0) {
        // Load state variables from file if specified and not already loaded
        try {
            vars.initial_values = load_vector_from_file(vars.state_file, vars.num_vars);
        } catch (const std::exception& e) {
            WARNING_0_OPT(e.what());
        }
    }
    return vars;
}

UmatOptions UmatOptions::from_toml(const toml::value& toml_input) {
    UmatOptions options;

    // Existing fields
    if (toml_input.contains("library_path") || toml_input.contains("library")) {
        options.library_path = toml_input.contains("library_path")
                                   ? toml::find<std::string>(toml_input, "library_path")
                                   : toml::find<std::string>(toml_input, "library");
    }

    if (toml_input.contains("function_name")) {
        options.function_name = toml::find<std::string>(toml_input, "function_name");
    }

    if (toml_input.contains("thermal")) {
        // Removed option: it was read but never had an effect (TEMP comes from the material's
        // temperature option)
        WARNING_0_OPT("Warning: the UMAT 'thermal' option was removed (it had no effect); "
                      "ignoring it");
    }

    // New dynamic loading fields
    if (toml_input.contains("load_strategy")) {
        options.load_strategy = ToLower(toml::find<std::string>(toml_input, "load_strategy"));
    }

    if (toml_input.contains("enable_dynamic_loading")) {
        options.enable_dynamic_loading = toml::find<bool>(toml_input, "enable_dynamic_loading");
    }

    if (toml_input.contains("search_paths")) {
        auto search_paths = toml::find<std::vector<std::string>>(toml_input, "search_paths");
        for (auto& search_path : search_paths) {
            options.search_paths.push_back(search_path);
        }
    }

    if (toml_input.contains("interface")) {
        options.interface = ToLower(toml::find<std::string>(toml_input, "interface"));
    }

    if (toml_input.contains("thread_safe")) {
        options.thread_safe = toml::find<bool>(toml_input, "thread_safe");
    }

    if (toml_input.contains("strain_measure")) {
        options.strain_measure = ToLower(toml::find<std::string>(toml_input, "strain_measure"));
    }

    if (toml_input.contains("rotate_stress")) {
        options.rotate_stress = toml::find<bool>(toml_input, "rotate_stress");
    }

    return options;
}

bool UmatOptions::is_valid_load_strategy() const {
    return (load_strategy == "persistent" || load_strategy == "load_on_setup" ||
            load_strategy == "lazy_load");
}

std::string ExaCMechModelOptions::get_effective_shortcut() const {
    if (!shortcut.empty()) {
        return shortcut;
    }

    // Derive shortcut from legacy fields
    if (xtal_type.empty() || slip_type.empty()) {
        return "";
    }
    std::string derived_shortcut = "evptn_" + xtal_type;
    // Map slip_type to the appropriate suffix
    if (xtal_type == "FCC" || xtal_type == "BCC") {
        if (slip_type == "POWERVOCE") {
            derived_shortcut += "_A";
        } else if (slip_type == "POWERVOCENL") {
            derived_shortcut += "_AH";
        } else if (slip_type == "MTSDD") {
            derived_shortcut += "_B";
        }
    } else if (xtal_type == "HCP") {
        if (slip_type == "MTSDD") {
            derived_shortcut += "_A";
        }
    }

    return derived_shortcut;
}

ExaCMechModelOptions ExaCMechModelOptions::from_toml(const toml::value& toml_input) {
    ExaCMechModelOptions options;

    if (toml_input.contains("shortcut")) {
        options.shortcut = toml::find<std::string>(toml_input, "shortcut");
    }

    if (toml_input.contains("xtal_type")) {
        options.xtal_type = toml::find<std::string>(toml_input, "xtal_type");
        std::transform(options.xtal_type.begin(),
                       options.xtal_type.end(),
                       options.xtal_type.begin(),
                       [](unsigned char c) {
                           return std::toupper(c);
                       });
    }

    if (toml_input.contains("slip_type")) {
        options.slip_type = toml::find<std::string>(toml_input, "slip_type");
        std::transform(options.slip_type.begin(),
                       options.slip_type.end(),
                       options.slip_type.begin(),
                       [](unsigned char c) {
                           return std::toupper(c);
                       });
    }

    if (options.shortcut.empty()) {
        options.shortcut = options.get_effective_shortcut();
    }
    auto param_index = ecmech::modelParamIndexMap(options.shortcut);
    options.gdot_size = param_index["num_slip_system"];
    options.hard_size = param_index["num_hardening"];

    return options;
}

MaterialModelOptions MaterialModelOptions::from_toml(const toml::value& toml_input) {
    MaterialModelOptions model_options;

    // Support both "crystal_plasticity" and the legacy "cp" key
    if (toml_input.contains("crystal_plasticity") || toml_input.contains("cp")) {
        const auto& key = toml_input.contains("crystal_plasticity") ? "crystal_plasticity" : "cp";
        model_options.crystal_plasticity = toml::find<bool>(toml_input, key);
    }

    // Parse UMAT-specific options
    if (toml_input.contains("UMAT")) {
        model_options.umat = UmatOptions::from_toml(toml::find(toml_input, "UMAT"));
    }

    // Parse ExaCMech-specific options
    if (toml_input.contains("ExaCMech")) {
        model_options.exacmech = ExaCMechModelOptions::from_toml(
            toml::find(toml_input, "ExaCMech"));
    }

    return model_options;
}

MaterialOptions MaterialOptions::from_toml(const toml::value& toml_input) {
    MaterialOptions options;

    // Support both "material_name" and "name"
    if (toml_input.contains("material_name") || toml_input.contains("name")) {
        const auto& key = toml_input.contains("material_name") ? "material_name" : "name";
        options.material_name = toml::find<std::string>(toml_input, key);
    }

    if (toml_input.contains("region_id")) {
        options.region_id = toml::find<int>(toml_input, "region_id");
    }

    if (toml_input.contains("mech_type")) {
        options.mech_type = string_to_mech_type(toml::find<std::string>(toml_input, "mech_type"));
    }

    if (toml_input.contains("temperature")) {
        if (toml_input.at("temperature").is_integer()) {
            options.temperature = static_cast<double>(toml::find<int>(toml_input, "temperature"));
        } else {
            options.temperature = toml::find<double>(toml_input, "temperature");
        }
    }

    // Parse material properties section
    if (toml_input.contains("Properties") || toml_input.contains("Matl_Props")) {
        // Support both naming conventions
        const auto& props_key = toml_input.contains("Properties") ? "Properties" : "Matl_Props";
        options.properties = MaterialProperties::from_toml(toml::find(toml_input, props_key));
    }

    // Parse state variables section
    if (toml_input.contains("State_Vars")) {
        // ExaCMech sets its own starting values, so its state variable file is not read
        options.state_vars = StateVariables::from_toml(toml::find(toml_input, "State_Vars"),
                                                       options.mech_type != MechType::EXACMECH);
    }

    // Parse grain information section
    if (toml_input.contains("Grain")) {
        options.grain_info = GrainInfo::from_toml(toml::find(toml_input, "Grain"));
    }

    // Parse model-specific options
    if (toml_input.contains("Model")) {
        options.model = MaterialModelOptions::from_toml(toml::find(toml_input, "Model"));
    }

    // Named state variables to visualize: a list of names or "all"
    if (toml_input.contains("visualize_state_vars")) {
        const auto& viz = toml_input.at("visualize_state_vars");
        if (viz.is_string()) {
            options.visualize_state_vars = {
                toml::find<std::string>(toml_input, "visualize_state_vars")};
        } else {
            options.visualize_state_vars = toml::find<std::vector<std::string>>(
                toml_input, "visualize_state_vars");
        }
    }

    return options;
}

std::vector<MaterialOptions> MaterialOptions::from_toml_array(const toml::value& toml_input) {
    std::vector<MaterialOptions> materials;

    // Check if we have an array of materials
    if (toml_input.is_array()) {
        const auto& arr = toml_input.as_array();
        for (const auto& item : arr) {
            materials.push_back(MaterialOptions::from_toml(item));
        }
    }
    // If it's a single table, parse it as one material
    else if (toml_input.is_table()) {
        materials.push_back(MaterialOptions::from_toml(toml_input));
    }

    return materials;
}

bool GrainInfo::validate(bool check_input_files, bool grains_from_hook) const {
    // On a restart the orientations come from the checkpointed state variables, so the
    // orientation file is neither required nor read. With [Mesh.Microstructure] the hook
    // generates the orientations in memory, so there is no orientation file either
    // (ExaOptions::validate refuses one in that case).
    const bool check_orientation_file = check_input_files && !grains_from_hook;
    if (check_orientation_file && !orientation_file) {
        WARNING_0_OPT("Error: Grain table was provided without providing an orientation file this "
                      "is required");
        return false;
    }

    if (check_orientation_file && orientation_file) {
        if (!std::filesystem::exists(*orientation_file)) {
            std::ostringstream err;
            err << "Error: Orientation file does not exist provided value: " << *orientation_file;
            WARNING_0_OPT(err.str());
            return false;
        }
    }

    if (ori_type == OriType::NOTYPE) {
        WARNING_0_OPT("Error: Orientation type within the Grain table was not provided a valid "
                      "value (quats, euler, or custom)");
        return false;
    }

    if (ori_type == OriType::QUAT && ori_stride != 4) {
        WARNING_0_OPT("Error: Orientation type `QUAT` within the Grain table was not provided a "
                      "valid stride: 4");
        return false;
    }

    if (ori_type == OriType::EULER && ori_stride != 3) {
        WARNING_0_OPT("Error: Orientation type `EULER` within the Grain table was not provided a "
                      "valid stride: 3");
        return false;
    }

    if (ori_type == OriType::CUSTOM && ori_stride < 1) {
        WARNING_0_OPT("Error: Orientation type `CUSTOM` within the Grain table requires a "
                      "positive ori_stride");
        return false;
    }

    // With [Mesh.Microstructure] the grain count is only known once the grains are generated;
    // the hook then sets num_grains (ExaOptions::validate requires it to be absent or 0)
    if (!grains_from_hook && num_grains < 1) {
        WARNING_0_OPT("Error: num_grains was provided a value less than 1");
        return false;
    }

    return true;
}

bool MaterialProperties::validate() const {
    if (static_cast<size_t>(num_props) != properties.size()) {
        WARNING_0_OPT("Error: MaterialProperties num_props != properties.size()");
        return false;
    }
    return true;
}

bool StateVariables::validate(bool check_input_files) const {
    // initial_values only seed a fresh run; on a restart the state comes from the checkpoint
    // (a deleted state file leaves initial_values empty after StateVariables::from_toml).
    if (check_input_files && static_cast<size_t>(num_vars) != initial_values.size()) {
        WARNING_0_OPT("Error: StateVariables num_vars != initial_values.size()");
        return false;
    }
    if (!library_path.empty() && register_function.empty() && initialize_function.empty() &&
        register_factory.empty() && initialize_factory.empty()) {
        WARNING_0_OPT("Warning: State_Vars library_path is set but neither register_function nor "
                      "initialize_function is given, so the library is not used");
    }
    return true;
}

bool UmatOptions::validate() const {
    if (enable_dynamic_loading && library_path.empty()) {
        WARNING_0_OPT("Error: UMAT library_path is required when dynamic loading is enabled");
        return false;
    }

    if (!is_valid_load_strategy()) {
        std::ostringstream err;
        err << "Error: Invalid load_strategy '" << load_strategy
            << "'. Must be 'persistent', 'load_on_setup', or 'lazy_load'";
        WARNING_0_OPT(err.str());
        return false;
    }

    if (strain_measure != "logarithmic" && strain_measure != "eulerian") {
        std::ostringstream err;
        err << "Error: Invalid UMAT strain_measure '" << strain_measure
            << "'. Must be 'logarithmic' or 'eulerian'";
        WARNING_0_OPT(err.str());
        return false;
    }

    if (interface != "standard" && interface != "batched") {
        std::ostringstream err;
        err << "Error: Invalid UMAT interface '" << interface
            << "'. Must be 'standard' or 'batched'";
        WARNING_0_OPT(err.str());
        return false;
    }

    if (is_batched()) {
        // The batched function has its own signature, so it can't be the built-in UMAT or a
        // function with one of the standard UMAT names (umat_call is the default
        // function_name): calling a standard UMAT as a batched one shifts every argument
        if (!enable_dynamic_loading) {
            WARNING_0_OPT("Error: UMAT interface = 'batched' needs a library "
                          "(enable_dynamic_loading = true and library_path)");
            return false;
        }
        const std::string name = ToLower(function_name);
        if (name.empty() || name == "auto" || name == "umat_call" || name == "umat" ||
            name == "userumat") {
            WARNING_0_OPT("Error: UMAT interface = 'batched' needs function_name set to the "
                          "name of the batched function in the library (not a standard UMAT "
                          "name such as umat, userumat or umat_call)");
            return false;
        }
        if (thread_safe) {
            WARNING_0_OPT("Warning: UMAT thread_safe only applies to interface = 'standard'; "
                          "a batched UMAT handles its own parallelism");
        }
    }

    return true;
}

bool ExaCMechModelOptions::validate() const {
    // Implement validation logic
    const auto eff_name = get_effective_shortcut();
    if (!eff_name.empty()) {
        try {
            ecmech::makeMatModel(eff_name);
        } catch (const std::exception& e) {
            std::ostringstream err;
            err << "Error: ExaCMech model name not recognized and threw the following exception: "
                << std::endl
                << e.what();
            WARNING_0_OPT(err.str());
            return false;
        }
    }
    return !eff_name.empty();
}

bool MaterialModelOptions::validate() const {
    if (!umat and !exacmech) {
        WARNING_0_OPT(
            "Error: Model table has not provided either an ExaCMech or UMAT table within it.");
        return false;
    }

    if (umat) {
        if (!umat->validate())
            return false;
    }

    if (exacmech) {
        if (!crystal_plasticity) {
            WARNING_0_OPT("Error: Model table is using an ExaCMech table but has not set variable "
                          "crystal_plasticity as true.");
            return false;
        }
        if (!exacmech->validate())
            return false;
    }

    return true;
}

bool MaterialOptions::validate(bool check_input_files, bool grains_from_hook) const {
    std::string mat_name = material_name + "_" + std::to_string(region_id);

    const bool viz_all = std::find(visualize_state_vars.begin(),
                                   visualize_state_vars.end(),
                                   "all") != visualize_state_vars.end();
    if (viz_all && visualize_state_vars.size() > 1) {
        std::ostringstream err;
        err << "Error: Material table for material_name_region# " << mat_name
            << " visualize_state_vars = \"all\" cannot be combined with other names";
        WARNING_0_OPT(err.str());
        return false;
    }

    if (mech_type == MechType::NOTYPE) {
        std::ostringstream err;
        err << "Error: Material table for material_name_region# " << mat_name
            << " the mech_type was not set a valid option";
        WARNING_0_OPT(err.str());
        return false;
    }

    if (temperature <= 0) {
        std::ostringstream err;
        err << "Error: Material table for material_name_region# " << mat_name
            << " the temperature was provided a negative value";
        WARNING_0_OPT(err.str());
        return false;
    }

    if (!properties.validate()) {
        std::ostringstream err;
        err << "Error: Material table for material_name_region# " << mat_name
            << " the Properties table had errors";
        WARNING_0_OPT(err.str());
        return false;
    }
    if (!state_vars.validate(check_input_files)) {
        std::ostringstream err;
        err << "Error: Material table for material_name_region# " << mat_name
            << " the State_Vars table had errors";
        WARNING_0_OPT(err.str());
        return false;
    }
    if (!model.validate()) {
        std::ostringstream err;
        err << "Error: Material table for material_name_region# " << mat_name
            << " the Model table had errors";
        WARNING_0_OPT(err.str());
        return false;
    }

    if (grain_info) {
        if (!grain_info->validate(check_input_files, grains_from_hook)) {
            std::ostringstream err;
            err << "Error: Material table for material_name_region# " << mat_name
                << " the Grain table had errors";
            WARNING_0_OPT(err.str());
            return false;
        }
    }

    if (model.crystal_plasticity) {
        if (!grain_info) {
            std::ostringstream err;
            err << "Error: Material table for material_name_region# " << mat_name
                << " the material model was set to use crystal plasticity model but the Grain "
                   "table was not set";
            WARNING_0_OPT(err.str());
            return false;
        }
    }

    if (model.exacmech && grain_info && grain_info->ori_type != OriType::QUAT) {
        std::ostringstream err;
        err << "Error: Material table for material_name_region# " << mat_name
            << " uses an ExaCMech model, which requires ori_type = \"quat\" in the Grain table";
        WARNING_0_OPT(err.str());
        return false;
    }

    if (model.exacmech) {
        const int num_properties = properties.num_props;
        const int num_state = state_vars.num_vars;

        auto index_map = ecmech::modelParamIndexMap(model.exacmech->shortcut);
        if (index_map["num_params"] == 0) {
            std::ostringstream err;
            err << "Error: Material model requires do not match you provided: " << num_properties
                << " and the model requires: " << index_map["num_params"]
                << " model shortcut: " << model.exacmech->shortcut
                << " material name: " << material_name << std::endl;
            WARNING_0_OPT(err.str());
            return false;
        }
        if (index_map["num_params"] != static_cast<size_t>(num_properties)) {
            std::ostringstream err;
            err << "Error: Number of parameters and what the model requires do not match you "
                   "provided: "
                << num_properties << " and the model requires: " << index_map["num_params"]
                << " model shortcut: " << model.exacmech->shortcut
                << " material name: " << material_name << std::endl;
            WARNING_0_OPT(err.str());
            return false;
        }

        const size_t num_hist = index_map["num_hist"] - 4 + ecmech::ne + 1;
        if ((index_map["num_hist"] - 4 + ecmech::ne + 1) != static_cast<size_t>(num_state)) {
            std::ostringstream err;
            err << "Error: Number of state variables and what the model requires do not match you "
                   "provided: "
                << num_state << " and the model requires: " << num_hist
                << " model shortcut: " << model.exacmech->shortcut
                << " material name: " << material_name << std::endl
                << "Note: the number of state variables does not account for the quaternions but "
                   "does include the number of energy and relative volume"
                << std::endl;
            WARNING_0_OPT(err.str());
            return false;
        }
    }

    return true;
}
